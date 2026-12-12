#!/usr/bin/env python3
"""Bitwise execution validation and timing for full-vision PiSSA GRU K2/K3."""

import argparse
import copy
import gc
import hashlib
import json
import statistics
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from gru_execution_runtime import OrderedParallelBackward
from transformers import AutoProcessor

from experiments.gru_gating.config import load_config
from experiments.gru_gating.runtime import gpu_lock, runtime
from experiments.window_spectral.cli import selected_train_records
from looped_vision.evaluation import evaluate
from looped_vision.frozen_nf4_cache import frozen_nf4_backward_cache
from looped_vision.gqa_data import EpochOrder, VQADataset, file_hash, read_manifest
from looped_vision.model_runtime import ROOT
from looped_vision.trainer import (
    atomic_json,
    make_optimizer,
    make_scheduler,
    read_checkpoint,
    restore_parameters,
    restore_rng,
    rng_state,
)
from looped_vision.training import answer_token_loss, memory_snapshot


class CachedDataset:
    def __init__(self, dataset, indices):
        self.records = [dataset.records[i] for i in indices]
        self.items = [dataset[i] for i in indices]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def state_digest(value):
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            item = item.detach().cpu().contiguous()
            digest.update(f"tensor:{item.dtype}:{tuple(item.shape)}".encode())
            digest.update(item.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                digest.update(repr(key).encode())
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            for child in item:
                visit(child)
        else:
            digest.update(repr(item).encode())

    visit(value)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/gru_gating/execution_optimization")
    parser.add_argument("--steps", type=int, default=6)
    args = parser.parse_args()
    if args.steps < 4:
        raise ValueError("At least four optimizer updates required")
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / "validation.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    saved = read_checkpoint(args.checkpoint)
    configs = {
        name: load_config(ROOT / f"experiments/gru_gating/configs/gru_{name}_100k.json")
        for name in ["k2", "k3"]
    }
    base = configs["k2"]["training"]
    records = selected_train_records(base, 100000)
    by_id = {record["id"]: i for i, record in enumerate(records)}
    profiles = json.loads(
        (ROOT / "artifacts/runs/gqa_naive_100k_seed42/preflight/train_input_profiles.json").read_text()
    )
    extreme = list(
        dict.fromkeys(
            max(profiles, key=lambda p: p[key])["id"]
            for key in ["sequence_length", "patches", "supervised_tokens"]
        )
    )
    biggest = sorted(profiles, key=lambda p: (p["sequence_length"], p["patches"]), reverse=True)
    stress_ids = list(dict.fromkeys(extreme + [p["id"] for p in biggest]))[:8]
    stress = [by_id[qid] for qid in stress_ids]
    order = list(
        EpochOrder(
            len(records), base["seed"], epoch=saved["state"]["epoch"], start=saved["state"]["next_sample"]
        )
    )
    indices = list(dict.fromkeys(stress + order))[: args.steps * 8]
    processor = AutoProcessor.from_pretrained(base["model_path"], local_files_only=True)
    data = CachedDataset(VQADataset(records, processor, base), indices)
    dev_records = read_manifest(base["dev_manifest"], role="dev")
    dev = CachedDataset(VQADataset(dev_records, processor, base, include_prompt=True), range(16))
    policies = [
        ("serial", 1, False),
        ("serial_cached", 1, True),
        ("parallel_two", 2, False),
        ("parallel_two_cached", 2, True),
        ("parallel_three", 3, False),
        ("parallel_three_cached", 3, True),
    ]
    report = {
        "status": "running",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": file_hash(args.checkpoint),
        "steps_per_policy": args.steps,
        "sample_ids": [data.records[i]["id"] for i in range(len(data))],
        "stress_ids": stress_ids,
        "dev_ids": [r["id"] for r in dev.records],
        "cases": {},
        "criterion": "Bitwise loss, preclip gradient, norm, parameters, AdamW/scheduler/RNG state; same dev predictions/NLL; reserved <=14GiB (2GiB allocator headroom)",
        "precision": "Vision/LoRA FP32; frozen decoder NF4/BF16; TF32 off; microbatch1/effective batch8",
    }
    atomic_json(result_path, report)
    began = time.perf_counter()
    with gpu_lock():
        for condition, config in configs.items():
            report["cases"][condition] = {}
            print(json.dumps({"condition": condition, "stage": "load"}), flush=True)
            with runtime(config) as (model, _wrapper, parameters, metadata):
                if condition == "k2":
                    if metadata != saved["identity"]["model"]:
                        raise ValueError("Runtime identity differs from the checkpoint")
                    restore_parameters(parameters, saved["parameters"])
                initial = {name: parameter.detach().cpu().clone() for name, parameter in parameters.items()}
                initial_rng = saved["rng"] if condition == "k2" else rng_state()
                references = []
                reference_metrics = reference_predictions = None

                def loss_function(item, current_model=model):
                    batch = {k: v.cuda(non_blocking=True) for k, v in item["full"].items()}
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        return answer_token_loss(current_model, batch)

                for name, workers, cache_enabled in policies:
                    print(json.dumps({"condition": condition, "policy": name}), flush=True)
                    restore_parameters(parameters, initial)
                    model.zero_grad(set_to_none=True)
                    model.train()
                    optimizer = make_optimizer(parameters, base)
                    scheduler = make_scheduler(optimizer, base, 12500)
                    if condition == "k2":
                        optimizer.load_state_dict(copy.deepcopy(saved["optimizer"]))
                        scheduler.load_state_dict(copy.deepcopy(saved["scheduler"]))
                    restore_rng(initial_rng)
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    case = {
                        "exact": True,
                        "updates": [],
                        "loss_max_abs": 0.0,
                        "gradient_max_abs": 0.0,
                        "parameters_max_abs": 0.0,
                        "optimizer_state_exact": True,
                        "scheduler_exact": True,
                        "rng_exact": True,
                    }
                    try:
                        with (
                            frozen_nf4_backward_cache(model, enabled=cache_enabled) as cache_stats,
                            (
                                OrderedParallelBackward(model, parameters, workers=workers)
                                if workers > 1
                                else nullcontext(None)
                            ) as parallel,
                        ):
                            for index in range(args.steps):
                                optimizer.zero_grad(set_to_none=True)
                                items = data.items[index * 8 : (index + 1) * 8]
                                torch.cuda.synchronize()
                                started = time.perf_counter()
                                if parallel is not None:
                                    values = parallel.backward(items, loss_function)
                                else:
                                    losses = []
                                    for item in items:
                                        loss = loss_function(item)
                                        (loss / 8).backward()
                                        losses.append(loss.detach())
                                        _ = float(loss.detach())
                                    values = torch.stack(losses)
                                if not torch.isfinite(values).all():
                                    raise FloatingPointError("Nonfinite task loss")
                                if not all(
                                    p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in parameters.values()
                                ):
                                    raise FloatingPointError("Missing/nonfinite gradient")
                                if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
                                    raise AssertionError("Frozen parameter received a gradient")
                                gradient = torch.cat([p.grad.detach().flatten() for p in parameters.values()])
                                norm = torch.nn.utils.clip_grad_norm_(
                                    parameters.values(), base["gradient_clip"], error_if_nonfinite=True
                                )
                                optimizer.step()
                                scheduler.step()
                                torch.cuda.synchronize()
                                seconds = time.perf_counter() - started
                                current = {
                                    "loss": values.cpu(),
                                    "gradient": gradient.cpu(),
                                    "norm": norm.cpu(),
                                    "parameters": torch.cat(
                                        [p.detach().flatten() for p in parameters.values()]
                                    ).cpu(),
                                    "optimizer": state_digest(optimizer.state_dict()),
                                    "scheduler": state_digest(scheduler.state_dict()),
                                    "rng": state_digest(rng_state()),
                                }
                                if name == "serial":
                                    references.append(current)
                                else:
                                    for field in ["loss", "gradient", "parameters", "norm"]:
                                        error = float((current[field] - references[index][field]).abs().max())
                                        key = field + "_max_abs"
                                        case[key] = max(case.get(key, 0.0), error)
                                        case["exact"] &= torch.equal(current[field], references[index][field])
                                    for field in ["optimizer", "scheduler", "rng"]:
                                        equal = current[field] == references[index][field]
                                        case[
                                            "optimizer_state_exact"
                                            if field == "optimizer"
                                            else field + "_exact"
                                        ] &= equal
                                        case["exact"] &= equal
                                case["updates"].append(
                                    {
                                        "step": index + 1,
                                        "seconds": seconds,
                                        "answer_nll": float(values.mean()),
                                    }
                                )
                                print(
                                    json.dumps(
                                        {
                                            "condition": condition,
                                            "policy": name,
                                            "step": index + 1,
                                            "exact": case["exact"],
                                            "seconds": seconds,
                                        }
                                    ),
                                    flush=True,
                                )
                            case["memory"] = memory_snapshot(torch.device("cuda:0"))
                            case["cache"] = dict(cache_stats)
                            metrics, predictions = evaluate(
                                model, processor, dev, {**base, "num_workers": 0}, torch.device("cuda:0")
                            )
                            if name == "serial":
                                reference_metrics, reference_predictions = metrics, predictions
                            case["dev_predictions_identical"] = predictions == reference_predictions
                            case["dev_nll_abs_difference"] = abs(
                                metrics["answer_nll"] - reference_metrics["answer_nll"]
                            )
                            case["accepted"] = bool(
                                case["exact"]
                                and case["dev_predictions_identical"]
                                and case["dev_nll_abs_difference"] == 0
                                and case["memory"]["peak_reserved_gib"] <= 14
                            )
                            case["median_update_seconds"] = statistics.median(
                                r["seconds"] for r in case["updates"][2:]
                            )
                    except torch.OutOfMemoryError as error:
                        case.update(accepted=False, error=f"OOM: {error}")
                        model.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                    report["cases"][condition][name] = case
                    atomic_json(result_path, report)
                    model.zero_grad(set_to_none=True)
                    del parallel
                    if "loss" in locals():
                        del loss
                del optimizer, scheduler, references, gradient, current, values
                model = _wrapper = parameters = loss_function = None
            gc.collect()
            torch.cuda.empty_cache()
    common = [
        name for name, _, _ in policies if all(report["cases"][case][name]["accepted"] for case in configs)
    ]
    selected = min(
        common, key=lambda name: sum(report["cases"][case][name]["median_update_seconds"] for case in configs)
    )
    report.update(status="complete", selected=selected, seconds=time.perf_counter() - began)
    atomic_json(result_path, report)
    workers, cache = next((workers, cache) for name, workers, cache in policies if name == selected)
    implementations = [
        ROOT / "scripts/gru_execution_runtime.py",
        ROOT / "scripts/gru_accelerated_vqa.py",
        ROOT / "scripts/run_gru_execution.py",
        ROOT / "scripts/validate_gru_execution.py",
        ROOT / "src/looped_vision/parallel_backward.py",
        ROOT / "src/looped_vision/frozen_nf4_cache.py",
    ]
    plan = {
        "format_version": 1,
        "validated": True,
        "selected": selected,
        "workers": workers,
        "cache_nf4": cache,
        "validation": str(result_path.resolve()),
        "validation_sha256": file_hash(result_path),
        "implementation_sha256": {str(p): file_hash(p) for p in implementations},
        "deployment_max_reserved_gib": 14.0,
        "family": "gru_gated_vision_v1",
    }
    atomic_json(args.output / "plan.json", plan)
    print(json.dumps({"selected": selected, "workers": workers, "cache_nf4": cache}), flush=True)


if __name__ == "__main__":
    main()
