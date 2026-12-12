#!/usr/bin/env python3
"""Measure gate-only training time for explicit synthetic VQA token shapes.

This is a workload benchmark, not a dataset or model-quality experiment. No
existing gate checkpoint is loaded or overwritten. Frozen downstream modules
remain in the gradient graph, as in the baseline training runner.
"""

import argparse
import gc
import importlib.util
import json
import platform
import statistics
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import torch
import transformers
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from looped_vision.data import prepare_vqa
from looped_vision.experiment import move, seed_all, sync
from looped_vision.qwen35 import LoopSpec, installed_loop
from looped_vision.training import answer_token_loss, memory_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="artifacts/checkpoints/Qwen3.5-2B")
    parser.add_argument("--resolutions", type=int, nargs="+", default=[256, 384, 512])
    parser.add_argument("--answer-lengths", type=int, nargs="+", default=[16, 256])
    parser.add_argument("--loops", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--warmup-updates", type=int, default=1)
    parser.add_argument("--timed-updates", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("reports/training_time_profile.json"))
    args = parser.parse_args()
    if min(args.accumulation, args.warmup_updates, args.timed_updates) < 1:
        raise ValueError("Positive accumulation, warmup and timed-update counts required")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    device = torch.device("cuda:0")
    seed_all(42)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    )
    model.requires_grad_(False)
    output = {
        "description": "Synthetic shape throughput; no real-dataset quality claim",
        "model": args.model,
        "checkpoint_provenance": json.loads((Path(args.model) / "research_provenance.json").read_text()),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "transformers_commit": subprocess.check_output(
            ["git", "-C", "third_party/transformers", "rev-parse", "HEAD"], text=True
        ).strip(),
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "optional_kernels": {
            name: importlib.util.find_spec(name) is not None for name in ["fla", "causal_conv1d"]
        },
        "microbatch": 1,
        "accumulation": args.accumulation,
        "warmup_updates": args.warmup_updates,
        "timed_updates": args.timed_updates,
        "measurement": "Synchronized wall time for forward + backward + clipping + AdamW + H2D copies",
        "excluded": "Initial encoding, checkpoint save, validation, data download; repeated CPU-encoded input",
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image_dir = Path("artifacts/training_time_profile")
    image_dir.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(output, indent=2) + "\n")

    for resolution in args.resolutions:
        image_path = image_dir / f"shape_{resolution}.png"
        Image.new("RGB", (resolution, resolution), (220, 30, 30)).save(image_path)
        for length in args.answer_lengths:
            # A leading-space word has one tokenizer token; actual counts are
            # recorded below rather than inferred from this requested length.
            example = {
                "image": str(image_path),
                "question": "What color is this image? Answer with the color name.",
                "answer": " ".join(["red"] * length),
            }
            encode_start = time.perf_counter()
            full, prompt = prepare_vqa(
                processor, example, resolution, torch.device("cpu"), length + 32, length + 256
            )
            encoding_seconds = time.perf_counter() - encode_start
            for loops in args.loops:
                seed_all(42)
                model.gradient_checkpointing_disable()
                model.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                spec = LoopSpec("lstm", loops, 12, 16, 128, -2.0, checkpoint_vision=True)
                case = {
                    "resolution": resolution,
                    "requested_answer_words": length,
                    "sequence_length": full["input_ids"].shape[1],
                    "prompt_tokens": prompt["input_ids"].shape[1],
                    "supervised_tokens": int(full["labels"].ne(-100).sum()),
                    "image_grid_thw": full["image_grid_thw"].tolist(),
                    "encoding_seconds_one_example": encoding_seconds,
                    "spec": asdict(spec),
                }
                print("Starting", resolution, length, loops, flush=True)
                try:
                    with installed_loop(model, spec) as wrapper:
                        parameters = list(wrapper.gate.parameters())
                        optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=0.0)
                        model.gradient_checkpointing_enable(
                            gradient_checkpointing_kwargs={"use_reentrant": False}
                        )
                        model.train()
                        case["trainable_parameters"] = sum(p.numel() for p in parameters)
                        durations = []
                        for update in range(args.warmup_updates + args.timed_updates):
                            if update == args.warmup_updates:
                                torch.cuda.reset_peak_memory_stats()
                            sync(device)
                            start = time.perf_counter()
                            optimizer.zero_grad(set_to_none=True)
                            for _ in range(args.accumulation):
                                batch = move(full, device)
                                with torch.autocast("cuda", dtype=torch.bfloat16):
                                    loss = answer_token_loss(model, batch)
                                if not torch.isfinite(loss):
                                    raise FloatingPointError("Non-finite loss")
                                (loss / args.accumulation).backward()
                                final_loss = loss.detach().item()
                                del loss, batch
                            grad = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                            if grad <= 0:
                                raise AssertionError("No gate gradient")
                            optimizer.step()
                            sync(device)
                            elapsed = time.perf_counter() - start
                            if update >= args.warmup_updates:
                                durations.append(elapsed)
                            print("Update", update + 1, "seconds", round(elapsed, 3), flush=True)
                        case.update(
                            status="complete",
                            optimizer_update_seconds=durations,
                            mean_update_seconds=statistics.mean(durations),
                            seconds_per_example=statistics.mean(durations) / args.accumulation,
                            minimum_update_seconds=min(durations),
                            maximum_update_seconds=max(durations),
                            final_loss=final_loss,
                            memory=memory_snapshot(device),
                        )
                        del optimizer, parameters, grad
                except torch.cuda.OutOfMemoryError as exc:
                    case.update(status="oom", error=str(exc))
                    print("OOM", resolution, length, loops, flush=True)
                finally:
                    model.gradient_checkpointing_disable()
                    model.zero_grad(set_to_none=True)
                    del wrapper
                output["cases"].append(case)
                save()
                print("Completed", json.dumps(case), flush=True)


if __name__ == "__main__":
    main()
