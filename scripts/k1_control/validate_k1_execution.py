#!/usr/bin/env python3
"""Validate K1/P0 ordered stream execution across updates and dev decoding."""

import argparse
import fcntl
import json
import statistics
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import AutoProcessor

from looped_vision.evaluation import evaluate
from looped_vision.frozen_nf4_cache import frozen_nf4_backward_cache
from looped_vision.gqa_data import VQADataset, file_hash, read_manifest
from looped_vision.model_runtime import ROOT as SOURCE_ROOT
from looped_vision.model_runtime import load_config, runtime
from looped_vision.parallel_backward import ParallelExampleBackward
from looped_vision.trainer import atomic_json, make_optimizer, read_checkpoint, restore_parameters
from looped_vision.training import answer_token_loss, memory_snapshot


class CachedDataset:
    def __init__(self, dataset, indices):
        self.records = [dataset.records[i] for i in indices]
        self.items = [dataset[i] for i in indices]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["P0"], default="P0")
    parser.add_argument("--config", default="configs/gqa_pilot.json")
    parser.add_argument(
        "--profiles", type=Path, default=Path("artifacts/gqa_preflight/train_input_profiles.json")
    )
    parser.add_argument("--checkpoint", default="artifacts/runs/gqa_pilot_seed42/P0/checkpoints/best.pt")
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/naive_100k_optimization/validation.json")
    )
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--lock-fd", type=int)
    parser.add_argument("--skip-cache-candidate", action="store_true")
    args = parser.parse_args()
    if args.steps < 4:
        raise ValueError("At least four optimizer updates are required")
    lock_path = Path("artifacts/locks/qwen35_gpu0.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    owned_lock = lock_path.open("a+") if args.lock_fd is None else None
    lock_fd = owned_lock.fileno() if owned_lock else args.lock_fd
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = {
        **load_config(args.config),
        "checkpoint_vision": False,
        "checkpoint_decoder": False,
        "delta_backend": "reference",
        "cache_frozen_nf4_backward": False,
        "independent_images": False,
        "parallel_examples": 1,
    }
    processor = AutoProcessor.from_pretrained(config["model_path"], local_files_only=True)
    trainset = VQADataset(read_manifest(config["train_manifest"], role="train"), processor, config)
    profiles = json.loads(args.profiles.read_text())
    if len(profiles) != len(trainset) or any(trainset.records[p["index"]]["id"] != p["id"] for p in profiles):
        raise ValueError("Input shape profiles do not match the selected training manifest")
    extreme = [
        max(profiles, key=lambda p: p[k])["index"]
        for k in ["sequence_length", "patches", "supervised_tokens"]
    ]
    indices = list(dict.fromkeys(extreme + list(range(len(trainset)))))[: args.steps * 8]
    if len(indices) != args.steps * 8:
        raise ValueError("Insufficient independent training examples for the requested check")
    data = CachedDataset(trainset, indices)
    devset = VQADataset(
        read_manifest(config["dev_manifest"], role="dev"), processor, config, include_prompt=True
    )
    dev = CachedDataset(devset, list(range(min(16, len(devset)))))
    report = {
        "case": args.case,
        "status": "running",
        "scope": "Training stress inputs; dev prediction identity; no final inference",
        "precision": {"vision": "FP32", "decoder_storage": "NF4", "decoder_compute": "BF16", "tf32": False},
        "effective_batch": 8,
        "microbatch": 1,
        "steps": args.steps,
        "sample_ids": [item["id"] for item in data.items],
        "cases": {},
        "acceptance": "Exact per-example loss, preclip gradient and parameter equality at every update; identical dev answers and NLL; peak reserved <=16GiB",
    }
    atomic_json(args.output, report)
    with runtime(config, args.case) as (model, _wrapper, parameters, metadata):
        restore_parameters(parameters, read_checkpoint(args.checkpoint)["parameters"])
        initial = {k: p.detach().cpu().clone() for k, p in parameters.items()}
        report["model_metadata"] = metadata
        reference = []
        reference_metrics = reference_predictions = None
        policies = [("serial", False, False), ("parallel_two", True, False)]
        if not args.skip_cache_candidate:
            policies.append(("parallel_two_cached", True, True))

        def loss_function(item):
            batch = {k: v.cuda(non_blocking=True) for k, v in item["full"].items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return answer_token_loss(model, batch)

        for name, parallel_enabled, cache_enabled in policies:
            print(json.dumps({"stage": name}), flush=True)
            restore_parameters(parameters, initial)
            model.zero_grad(set_to_none=True)
            model.train()
            optimizer = make_optimizer(parameters, config)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            case = {
                "exact": True,
                "updates": [],
                "loss_max_abs": 0.0,
                "gradient_max_abs": 0.0,
                "parameter_max_abs": 0.0,
            }
            with (
                frozen_nf4_backward_cache(model, enabled=cache_enabled) as cache_stats,
                (
                    ParallelExampleBackward(model, parameters) if parallel_enabled else nullcontext(None)
                ) as parallel,
            ):
                for index in range(args.steps):
                    optimizer.zero_grad(set_to_none=True)
                    items = data.items[index * 8 : (index + 1) * 8]
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    if parallel:
                        values = parallel.backward(items, loss_function)
                    else:
                        losses = []
                        for item in items:
                            loss = loss_function(item)
                            if not torch.isfinite(loss):
                                raise FloatingPointError("Nonfinite loss")
                            (loss / 8).backward()
                            losses.append(loss.detach())
                            _ = float(loss.detach())  # Preserve original per-example host synchronization.
                        values = torch.stack(losses)
                    if not torch.isfinite(values).all():
                        raise FloatingPointError("Nonfinite example loss")
                    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters.values()):
                        raise FloatingPointError("Disconnected/nonfinite LoRA gradient")
                    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
                        raise AssertionError("Frozen parameter received a gradient")
                    gradient = torch.cat([p.grad.detach().flatten() for p in parameters.values()])
                    torch.nn.utils.clip_grad_norm_(
                        parameters.values(), config["gradient_clip"], error_if_nonfinite=True
                    )
                    optimizer.step()
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - started
                    current = {
                        "loss": values.cpu(),
                        "gradient": gradient.cpu(),
                        "parameters": torch.cat([p.detach().flatten() for p in parameters.values()]).cpu(),
                    }
                    if name == "serial":
                        reference.append(current)
                    else:
                        for field, value in current.items():
                            delta = float((value - reference[index][field]).abs().max())
                            error_key = "parameter_max_abs" if field == "parameters" else field + "_max_abs"
                            case[error_key] = max(case[error_key], delta)
                            case["exact"] &= torch.equal(value, reference[index][field])
                    case["updates"].append(
                        {"step": index + 1, "seconds": seconds, "answer_nll": values.mean().item()}
                    )
                    if (index + 1) % 4 == 0:
                        print(
                            json.dumps({"case": name, "step": index + 1, "exact": case["exact"]}), flush=True
                        )
                case["cache"] = dict(cache_stats)
                case["memory"] = memory_snapshot(torch.device("cuda"))
                case["median_update_seconds"] = statistics.median(
                    row["seconds"] for row in case["updates"][2:]
                )
                metrics, predictions = evaluate(
                    model, processor, dev, {**config, "num_workers": 0}, torch.device("cuda")
                )
                if name == "serial":
                    reference_metrics, reference_predictions = metrics, predictions
                case["dev_predictions_identical"] = predictions == reference_predictions
                case["dev_nll_abs_difference"] = abs(metrics["answer_nll"] - reference_metrics["answer_nll"])
                case["accepted"] = bool(
                    case["exact"]
                    and case["dev_predictions_identical"]
                    and case["dev_nll_abs_difference"] == 0
                    and case["memory"]["peak_reserved_gib"] <= 16
                )
                report["cases"][name] = case
                atomic_json(args.output, report)
                if name != "serial" and not case["accepted"]:
                    print(
                        json.dumps(
                            {
                                "rejected": name,
                                "loss_max_abs": case["loss_max_abs"],
                                "gradient_max_abs": case["gradient_max_abs"],
                            }
                        ),
                        flush=True,
                    )
            model.zero_grad(set_to_none=True)

    selected = "serial"
    for candidate in ["parallel_two", "parallel_two_cached"]:
        if candidate not in report["cases"]:
            continue
        case = report["cases"][candidate]
        if (
            case["accepted"]
            and case["median_update_seconds"] < report["cases"][selected]["median_update_seconds"] / 1.08
        ):
            selected = candidate
    if not report["cases"]["parallel_two"]["accepted"]:
        report["status"] = "rejected"
        atomic_json(args.output, report)
        raise RuntimeError("K1 concurrent execution did not preserve exact numerical results")
    # Match the Naive execution policy; choose no architecture/hyperparameters
    # from dev scores. Throughput is measured and reported independently.
    selected = "parallel_two"
    report["selection_policy"] = "Same numerically validated two-stream policy as the Naive control"
    report.update(
        status="complete",
        selected=selected,
        selected_execution={
            "parallel_examples": 2 if selected.startswith("parallel") else 1,
            "cache_frozen_nf4_backward": selected.endswith("cached"),
            "checkpoint_vision": False,
            "checkpoint_decoder": False,
            "delta_backend": "reference",
        },
        source_sha256={
            str(p.resolve()): file_hash(p) for p in (SOURCE_ROOT / "src/looped_vision").glob("*.py")
        },
    )
    atomic_json(args.output, report)
    print(json.dumps({"selected": selected, "execution": report["selected_execution"]}), flush=True)
    if owned_lock:
        owned_lock.close()


if __name__ == "__main__":
    main()
