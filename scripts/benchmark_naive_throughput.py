#!/usr/bin/env python3
"""Exclusive-GPU P1 throughput, gradient and optimizer-update comparisons.

Uses training examples and a trained adapter, never final evaluation results.
The NF4/BF16 decoder, FP32 vision, TF32 policy and effective batch eight stay fixed.
"""

import argparse
import fcntl
import json
import statistics
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from performance_runtime import checkpoint_policy, collate_visual, question_losses
from transformers import AutoProcessor

from looped_vision.delta_execution import delta_execution
from looped_vision.gqa_data import VQADataset, read_manifest
from looped_vision.model_runtime import load_config, parameter_hash, runtime
from looped_vision.parallel_backward import ParallelExampleBackward
from looped_vision.trainer import atomic_json, make_optimizer, read_checkpoint, restore_parameters
from looped_vision.training import answer_token_loss, memory_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/gqa_pilot.json")
    parser.add_argument("--checkpoint", default="artifacts/runs/gqa_pilot_seed42/P1/checkpoints/best.pt")
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/naive_100k_optimization/initial_benchmark")
    )
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--updates", type=int, default=4)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--delta-backend", choices=["reference", "script", "stack"], default="reference")
    parser.add_argument("--skip-checkpoint-case", action="store_true")
    parser.add_argument("--padding-side", choices=["left", "right"], default="left")
    parser.add_argument("--independent-vision", action="store_true")
    parser.add_argument("--cache-nf4-backward", action="store_true")
    parser.add_argument("--parallel-examples", type=int, choices=[1, 2], default=1)
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("artifacts/naive_100k_optimization/initial_benchmark/reference.pt"),
    )
    args = parser.parse_args()
    if any(b < 1 or 8 % b for b in args.batches) or args.updates < 1:
        raise ValueError("Positive microbatches dividing effective batch eight are required")
    args.output.mkdir(parents=True, exist_ok=True)
    lock_path = Path("artifacts/locks/qwen35_gpu0.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.cuda.set_per_process_memory_fraction(0.8)
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        config = load_config(args.config)
        config["torch_num_threads"] = args.threads
        config["independent_images"] = args.independent_vision
        config["cache_frozen_nf4_backward"] = args.cache_nf4_backward
        processor = AutoProcessor.from_pretrained(config["model_path"], local_files_only=True)
        dataset = VQADataset(read_manifest(config["train_manifest"], role="train"), processor, config)
        profiles = json.loads(Path("artifacts/gqa_preflight/train_input_profiles.json").read_text())
        extreme = [
            max(profiles, key=lambda p: p[k])["index"]
            for k in ["sequence_length", "patches", "supervised_tokens"]
        ]
        count = 8 * max(args.updates + 1, 5)
        indices = list(dict.fromkeys(extreme + list(range(len(dataset)))))[:count]
        items = [dataset[i] for i in indices]
        report = {
            "precision": {"vision": "FP32", "decoder": "NF4/BF16", "tf32": False},
            "effective_batch": 8,
            "cpu_threads": args.threads,
            "timing_scope": "Cached CPU encoding; H2D, forward, backward, clipping, AdamW; excludes loading/eval",
            "source_checkpoint": args.checkpoint,
            "sample_ids": [x["id"] for x in items],
            "input_profiles": [x["profile"] for x in items],
            "cases": {},
        }
        saved = read_checkpoint(args.checkpoint)
        with (
            runtime(config, "P1") as (model, wrapper, parameters, metadata),
            delta_execution(args.delta_backend) as delta_diagnostics,
            (
                ParallelExampleBackward(model, parameters)
                if args.parallel_examples == 2
                else nullcontext(None)
            ) as parallel,
        ):
            restore_parameters(parameters, saved["parameters"])
            initial = {k: p.detach().cpu().clone() for k, p in parameters.items()}
            report["model_metadata"] = metadata
            report["delta_execution"] = delta_diagnostics
            report["initial_adapter_hash"] = parameter_hash(parameters)

            def update(group, microbatch, optimizer):
                optimizer.zero_grad(set_to_none=True)
                if parallel is not None:

                    def loss_function(item):
                        batch = {k: v.cuda(non_blocking=True) for k, v in item["full"].items()}
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            return answer_token_loss(model, batch)

                    values = parallel.backward(group, loss_function)
                    gradients = torch.cat([p.grad.detach().flatten() for p in parameters.values()])
                    torch.nn.utils.clip_grad_norm_(
                        parameters.values(), config["gradient_clip"], error_if_nonfinite=True
                    )
                    optimizer.step()
                    return values.cpu(), gradients.cpu()
                losses = []
                for start in range(0, len(group), microbatch):
                    part = group[start : start + microbatch]
                    cpu_batch = (
                        part[0]["full"]
                        if microbatch == 1
                        else collate_visual(
                            part,
                            kind="full",
                            pad_token_id=processor.tokenizer.pad_token_id,
                            padding_side=args.padding_side,
                        )
                    )
                    batch = {k: v.cuda(non_blocking=True) for k, v in cpu_batch.items()}
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        values = (
                            answer_token_loss(model, batch).reshape(1)
                            if microbatch == 1
                            else question_losses(model, batch)
                        )
                    (values.sum() / len(group)).backward()
                    losses.append(values.detach())
                values = torch.cat(losses)
                if not torch.isfinite(values).all():
                    raise FloatingPointError("Nonfinite probe loss")
                if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters.values()):
                    raise FloatingPointError("Missing/nonfinite probe gradient")
                grad = torch.cat([p.grad.detach().flatten() for p in parameters.values()])
                torch.nn.utils.clip_grad_norm_(
                    parameters.values(), config["gradient_clip"], error_if_nonfinite=True
                )
                optimizer.step()
                return values.cpu(), grad.cpu()

            reference_loss = reference_grad = reference_delta = None
            policies = ([] if args.skip_checkpoint_case else [("checkpoint_b1", 1, True)]) + [
                (f"no_checkpoint_b{b}", b, False) for b in args.batches
            ]
            for name, batch_size, checkpointing in policies:
                print(json.dumps({"stage": name}), flush=True)
                restore_parameters(parameters, initial)
                checkpoint_policy(model, wrapper, checkpointing)
                model.train()
                optimizer = make_optimizer(parameters, config)
                for group in optimizer.param_groups:
                    group["lr"] = 3e-5
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                try:
                    loss, grad = update(items[:8], batch_size, optimizer)
                    delta = torch.cat(
                        [(p.detach().cpu() - initial[k]).flatten() for k, p in parameters.items()]
                    )
                    case = {"losses": loss.tolist(), "memory": memory_snapshot(torch.device("cuda"))}
                    if reference_loss is None:
                        reference_loss, reference_grad, reference_delta = loss, grad, delta
                        torch.save(
                            {"loss": loss, "gradient": grad, "update": delta}, args.output / "reference.pt"
                        )
                    err = grad.double() - reference_grad.double()
                    case["comparison"] = {
                        "loss_max_abs": float((loss - reference_loss).abs().max()),
                        "gradient_max_abs": float(err.abs().max()),
                        "gradient_relative_l2": float(
                            err.norm() / reference_grad.double().norm().clamp_min(1e-30)
                        ),
                        "gradient_cosine": float(
                            torch.nn.functional.cosine_similarity(
                                grad.double(), reference_grad.double(), dim=0
                            )
                        ),
                        "optimizer_update_max_abs": float((delta - reference_delta).abs().max()),
                    }
                    if args.reference.exists():
                        external = torch.load(args.reference, map_location="cpu", weights_only=True)
                        difference = grad.double() - external["gradient"].double()
                        case["original_reference_comparison"] = {
                            "loss_max_abs": float((loss - external["loss"]).abs().max()),
                            "gradient_max_abs": float(difference.abs().max()),
                            "gradient_relative_l2": float(
                                difference.norm() / external["gradient"].double().norm().clamp_min(1e-30)
                            ),
                            "gradient_allclose": bool(
                                torch.allclose(grad, external["gradient"], atol=2e-6, rtol=1e-4)
                            ),
                            "optimizer_update_max_abs": float((delta - external["update"]).abs().max()),
                        }
                    durations = []
                    for index in range(args.updates):
                        torch.cuda.synchronize()
                        started = time.perf_counter()
                        update(items[(index + 1) * 8 : (index + 2) * 8], batch_size, optimizer)
                        torch.cuda.synchronize()
                        durations.append(time.perf_counter() - started)
                    case.update(
                        seconds=durations,
                        median_update_seconds=statistics.median(durations),
                        examples_per_second=8 / statistics.median(durations),
                        memory=memory_snapshot(torch.device("cuda")),
                    )
                except torch.cuda.OutOfMemoryError as error:
                    case = {"oom": str(error), "accepted": False}
                    model.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                report["cases"][name] = case
                atomic_json(args.output / "benchmark.json", report)
                print(json.dumps({"case": name, **case}), flush=True)
                del optimizer

            if args.profile:
                restore_parameters(parameters, initial)
                checkpoint_policy(model, wrapper, False)
                optimizer = make_optimizer(parameters, config)
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                    record_shapes=True,
                ) as prof:
                    update(items[:8], 1, optimizer)
                    torch.cuda.synchronize()
                prof.export_chrome_trace(str(args.output / "trace.json"))
                (args.output / "profile_cuda.txt").write_text(
                    prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=35)
                )
                (args.output / "profile_cpu.txt").write_text(
                    prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=35)
                )
                report["profile"] = str(args.output / "trace.json")
                atomic_json(args.output / "benchmark.json", report)


if __name__ == "__main__":
    main()
