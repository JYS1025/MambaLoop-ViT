#!/usr/bin/env python3
"""Exclusive-GPU numerical checks and bounded execution-policy benchmarks.

Only train/development inputs are inspected. No validation accuracy selects
settings: prediction identity, loss tolerance, finite gradients, memory and
throughput are the acceptance criteria. No optimizer update is performed.
"""

import argparse
import fcntl
import gc
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
from performance_runtime import checkpoint_policy, digest, evaluate_batched
from transformers import AutoProcessor

from looped_vision.evaluation import evaluate
from looped_vision.gqa_data import VQADataset, read_manifest
from looped_vision.model_runtime import CASES, ROOT, configure, load_config, parameter_hash, runtime
from looped_vision.trainer import atomic_json, read_checkpoint, restore_parameters, restore_rng, rng_state
from looped_vision.training import answer_token_loss, memory_snapshot


class CachedDataset:
    def __init__(self, dataset, indices):
        self.records = [dataset.records[i] for i in indices]
        self.items = [dataset[i] for i in indices]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def stamp():
    return datetime.now(UTC).isoformat()


def announce(**values):
    print(json.dumps({"time": stamp(), **values}), flush=True)


def gradients(model, parameters, wrapper, items, *, checkpointing):
    checkpoint_policy(model, wrapper, checkpointing)
    model.train()
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    losses = []
    for item in items:
        batch = {key: value.cuda() for key, value in item["full"].items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = answer_token_loss(model, batch)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite probe loss")
        (loss / len(items)).backward()
        losses.append(float(loss.detach()))
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters.values()):
        raise FloatingPointError("Missing/non-finite trainable probe gradient")
    result = {name: p.grad.detach().cpu().clone() for name, p in parameters.items()}
    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise AssertionError("A frozen parameter received a gradient")
    return {"losses": losses, "seconds": seconds, "memory": memory_snapshot(torch.device("cuda:0"))}, result


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = ROOT / "artifacts/locks/qwen35_gpu0.lock"
    with lock.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = load_config(args.config)
        configure(config)
        if torch.cuda.mem_get_info()[0] < 17 * 2**30:
            raise RuntimeError("Probe requires an otherwise idle GPU with at least 17GiB free")
        torch.cuda.set_per_process_memory_fraction(0.80)
        implementation = [
            ROOT / "scripts" / name
            for name in [
                "performance_runtime.py",
                "accelerated_vqa.py",
                "run_gqa_accelerated.py",
                "check_performance.py",
                "apply_acceleration.py",
                "run_gqa_overnight.py",
            ]
        ]
        implementation_sha256 = {str(p): digest(p) for p in implementation}
        # Encoding is cached only for this small benchmark, outside production.
        config_probe = {**config, "num_workers": 0}
        processor = AutoProcessor.from_pretrained(config["model_path"], local_files_only=True)
        dev = VQADataset(
            read_manifest(config["dev_manifest"], role="dev"), processor, config, include_prompt=True
        )
        train = VQADataset(read_manifest(config["train_manifest"], role="train"), processor, config)
        profiles = {}
        for role, dataset in [("train", train), ("dev", dev)]:
            path = ROOT / f"artifacts/gqa_preflight/{role}_input_profiles.json"
            rows = json.loads(path.read_text())
            if len(rows) != len(dataset) or any(dataset.records[r["index"]]["id"] != r["id"] for r in rows):
                raise ValueError("Preflight shape profiles differ from the current manifests")
            profiles[role] = rows
        # Stress the actual longest sequence, largest grid and longest answer;
        # interleave sequence-length quantiles to exercise left padding.
        extrema = [
            max(profiles["dev"], key=lambda r: r[key])["index"]
            for key in ["sequence_length", "patches", "supervised_tokens"]
        ]
        ordered = sorted(profiles["dev"], key=lambda r: r["sequence_length"])
        quantiles = [
            ordered[round(i * (len(ordered) - 1) / (args.samples - 1))]["index"] for i in range(args.samples)
        ]
        indices = list(dict.fromkeys(extrema + quantiles + list(range(len(dev)))))[: args.samples]
        cached = CachedDataset(dev, indices)
        train_indices = list(
            dict.fromkeys(
                [
                    max(profiles["train"], key=lambda r: r[key])["index"]
                    for key in ["sequence_length", "patches", "supervised_tokens"]
                ]
                + list(range(len(train)))
            )
        )[:4]
        train_items = [train[i] for i in train_indices]
        report = {
            "started_at": stamp(),
            "precision": {"vision": "FP32", "decoder": "NF4/BF16", "TF32": False},
            "scope": "Four training examples for gradients; development canary for greedy/NLL checks; no final data",
            "canary_question_ids": [item["id"] for item in cached.items],
            "canary_profiles": [item["profile"] for item in cached.items],
            "training_canary_question_ids": [item["id"] for item in train_items],
            "training_canary_profiles": [item["profile"] for item in train_items],
            "acceptance": {
                "gradient_atol": 2e-6,
                "gradient_rtol": 1e-4,
                "nll_mean_atol": 0.005,
                "prediction_mismatches": 0,
                "max_reserved_gib": 16,
                "minimum_speedup": 1.08,
            },
            "cases": {},
        }
        for case in CASES:
            announce(case=case, stage="loading")
            with runtime(config, case) as (model, wrapper, parameters, metadata):
                checkpoint = None
                if case.startswith("P"):
                    checkpoint = (
                        args.run / case / "checkpoints" / ("latest.pt" if case == "P4" else "best.pt")
                    )
                    saved = read_checkpoint(checkpoint)
                    if saved["identity"]["model"] != metadata:
                        raise ValueError("Probe model identity differs from trained checkpoint")
                    restore_parameters(parameters, saved["parameters"])
                result = {
                    "checkpoint": str(checkpoint) if checkpoint else None,
                    "checkpoint_sha256": digest(checkpoint) if checkpoint else None,
                }
                initial_parameter_hash = parameter_hash(parameters)
                if parameters:
                    announce(case=case, stage="gradient_equivalence")
                    original_rng = rng_state()
                    torch.cuda.reset_peak_memory_stats()
                    reference, grads = gradients(model, parameters, wrapper, train_items, checkpointing=True)
                    restore_rng(original_rng)
                    model.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    candidate, actual = gradients(
                        model, parameters, wrapper, train_items, checkpointing=False
                    )
                    max_abs, squared_error, squared_ref = 0.0, 0.0, 0.0
                    passed = True
                    for name in grads:
                        error = (actual[name] - grads[name]).float()
                        max_abs = max(max_abs, float(error.abs().max()))
                        squared_error += float(error.double().square().sum())
                        squared_ref += float(grads[name].double().square().sum())
                        try:
                            torch.testing.assert_close(actual[name], grads[name], atol=2e-6, rtol=1e-4)
                        except AssertionError:
                            passed = False
                    result["training"] = {
                        "reference": reference,
                        "no_checkpoint": candidate,
                        "gradient_allclose": passed,
                        "gradient_max_abs": max_abs,
                        "gradient_relative_l2": (squared_error / max(squared_ref, 1e-30)) ** 0.5,
                        "loss_max_abs": max(
                            abs(a - b) for a, b in zip(reference["losses"], candidate["losses"])
                        ),
                    }
                    del grads, actual
                    if case == "P4":
                        timings = {"checkpoint": [], "no_checkpoint": []}
                        for _ in range(3):
                            for enabled, name in [(True, "checkpoint"), (False, "no_checkpoint")]:
                                value, grad = gradients(
                                    model, parameters, wrapper, train_items, checkpointing=enabled
                                )
                                timings[name].append(value["seconds"])
                                del grad
                        result["training"]["timings"] = timings
                        result["training"]["median_speedup"] = statistics.median(
                            timings["checkpoint"]
                        ) / statistics.median(timings["no_checkpoint"])
                    model.zero_grad(set_to_none=True)
                model.eval()
                announce(case=case, stage="evaluation_reference")
                torch.cuda.synchronize()
                start = time.perf_counter()
                base, predictions = evaluate(model, processor, cached, config_probe, torch.device("cuda:0"))
                torch.cuda.synchronize()
                base_seconds = time.perf_counter() - start
                result["evaluation_reference"] = {"seconds": base_seconds, "answer_nll": base["answer_nll"]}
                result["evaluation_candidates"] = {}
                for size in args.batches:
                    announce(case=case, stage="evaluation_candidate", batch_size=size)
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    metrics, generated = evaluate_batched(
                        model, processor, cached, config_probe, torch.device("cuda:0"), batch_size=size
                    )
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - start
                    mismatches = [
                        a["questionId"]
                        for a, b in zip(predictions, generated, strict=True)
                        if a["questionId"] != b["questionId"] or a["prediction"] != b["prediction"]
                    ]
                    memory = memory_snapshot(torch.device("cuda:0"))
                    delta = abs(metrics["answer_nll"] - base["answer_nll"])
                    result["evaluation_candidates"][str(size)] = {
                        "seconds": seconds,
                        "speedup": base_seconds / seconds,
                        "nll_mean_abs_difference": delta,
                        "mismatches": mismatches,
                        "memory": memory,
                        "execution": metrics["execution"],
                        "accepted": not mismatches and delta <= 0.005 and memory["peak_reserved_gib"] <= 16,
                    }
                if parameter_hash(parameters) != initial_parameter_hash:
                    raise RuntimeError("A benchmark changed trainable model parameters")
                result["parameters_unchanged"] = True
                report["cases"][case] = result
                atomic_json(output / "benchmark.json", report)
                announce(case=case, stage="complete", result=result)
            del model, wrapper, parameters
            gc.collect()
            torch.cuda.empty_cache()
        training_ok = all(
            report["cases"][c]["training"]["gradient_allclose"]
            and report["cases"][c]["training"]["loss_max_abs"] <= 1e-6
            and report["cases"][c]["training"]["no_checkpoint"]["memory"]["peak_reserved_gib"] <= 16
            for c in CASES
            if c.startswith("P")
        )
        speedup = report["cases"]["P4"]["training"]["median_speedup"]
        accepted = [
            b
            for b in args.batches
            if all(report["cases"][c]["evaluation_candidates"][str(b)]["accepted"] for c in CASES)
        ]

        def aggregate_speedup(b):
            return sum(report["cases"][c]["evaluation_reference"]["seconds"] for c in CASES) / sum(
                report["cases"][c]["evaluation_candidates"][str(b)]["seconds"] for c in CASES
            )

        accepted = [b for b in accepted if aggregate_speedup(b) >= 1.08]
        selected = max(accepted, key=aggregate_speedup) if accepted else 1
        if implementation_sha256 != {str(p): digest(p) for p in implementation}:
            raise RuntimeError("Optimization implementation changed during validation")
        plan = {
            "format_version": 1,
            "validated": True,
            "validated_at": stamp(),
            "benchmark": str(output / "benchmark.json"),
            "benchmark_sha256": digest(output / "benchmark.json"),
            "implementation_sha256": implementation_sha256,
            "disable_training_checkpointing": training_ok and speedup >= 1.08,
            "training_microbatch": 1,
            "effective_training_batch": config["gradient_accumulation"],
            "evaluation_batch_size": selected,
            "greedy_margin": 0.5,
            "measured_training_speedup": speedup,
            "measured_evaluation_speedup": aggregate_speedup(selected) if selected > 1 else 1.0,
            "training_memory_target_gib": 16,
            "limits": [
                "Finite development canary is not proof of bitwise equivalence for every future input",
                "Legacy/current training wall times use different execution policies; do not attribute this to architecture",
                "No dependency, quantization, precision, optimizer or training-data changes",
            ],
        }
        report["finished_at"] = stamp()
        report["selection"] = {
            k: plan[k]
            for k in [
                "disable_training_checkpointing",
                "evaluation_batch_size",
                "measured_training_speedup",
                "measured_evaluation_speedup",
            ]
        }
        atomic_json(output / "benchmark.json", report)
        plan["benchmark_sha256"] = digest(output / "benchmark.json")
        atomic_json(output / "plan.json", plan)
        announce(stage="validated", plan=plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/gqa_pilot.json")
    parser.add_argument("--run", type=Path, default=ROOT / "artifacts/runs/gqa_pilot_seed42")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--batches", type=int, nargs="+", default=[2, 4])
    args = parser.parse_args()
    if not 2 <= args.samples <= 48 or not args.batches or any(b < 2 or b > 8 for b in args.batches):
        parser.error("Use 2–48 canary examples and evaluation batches in 2–8")
    run(args)


if __name__ == "__main__":
    main()
