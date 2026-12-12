"""Bounded real-model checks: initialization, task gradients, update, and reload."""

import argparse
import gc
import json
import time
from dataclasses import replace
from pathlib import Path

import torch
from transformers import AutoProcessor

from looped_vision.gqa_data import VQADataset
from looped_vision.model_runtime import parameter_hash
from looped_vision.qwen35 import LoopedQwen35Vision, LoopSpec
from looped_vision.trainer import (
    atomic_json,
    make_optimizer,
    make_scheduler,
    read_checkpoint,
    restore_parameters,
    save_checkpoint,
)
from looped_vision.training import answer_token_loss, memory_snapshot

from .cli import selected_train_records
from .config import ROOT, load_config
from .runtime import gpu_lock, runtime

VARIANTS = [
    ("native_k1", 12, 20, 1),
    ("primary_12_19_k2", 12, 20, 2),
    ("late_16_19_k3", 16, 20, 3),
    ("current_12_15_k3", 12, 16, 3),
    ("broad_10_22_k2", 10, 23, 2),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiments/window_spectral/configs/primary_12_19_k2_pissa.json")
    parser.add_argument("--output", default="reports/window_spectral/preflight.json")
    args = parser.parse_args()
    config = load_config(args.config)
    # This is a two-update correctness check, not a shortened accuracy experiment.
    config["training"].update(num_workers=0, warmup_ratio=0.0)
    base = config["training"]
    output = Path(args.output)
    checkpoint_path = ROOT / "artifacts/window_spectral/preflight/checkpoint.pt"
    if output.exists() or checkpoint_path.exists():
        raise FileExistsError("Preflight artifacts already exist; preserve them or choose a fresh location")
    processor = AutoProcessor.from_pretrained(base["model_path"], local_files_only=True)
    records = selected_train_records(base, 2)
    dataset = VQADataset(records, processor, base)
    items = [dataset[i] for i in range(len(dataset))]
    result = {
        "status": "running",
        "purpose": "Two train-only optimizer updates; no accuracy claim",
        "sample_ids": [r["id"] for r in records],
        "optimizer_updates": 0,
        "config": config,
        "variants": {},
    }
    atomic_json(output, result)
    reference_features = {}

    def before_adapter(model):
        with torch.no_grad():
            for name, start, stop, loops in VARIANTS:
                wrapper = LoopedQwen35Vision(model.model.visual, LoopSpec("naive", loops, start, stop))
                reference_features[name] = []
                for item in items:
                    full = item["full"]
                    features = wrapper(
                        full["pixel_values"].cuda(), full["image_grid_thw"].cuda()
                    ).pooler_output
                    reference_features[name].append(features.cpu())
        print("Native FP32 features captured for five window/count configurations", flush=True)

    started = time.perf_counter()
    try:
        with gpu_lock():
            print("Loading model and initializing full-SVD PiSSA; no randomized SVD", flush=True)
            with runtime(config, before_adapter=before_adapter) as (model, wrapper, parameters, metadata):
                print("PiSSA initialized; checking visual outputs and task gradients", flush=True)
                result["metadata"] = metadata
                spec = wrapper.spec
                with torch.no_grad():
                    for name, start, stop, loops in VARIANTS:
                        wrapper.spec = replace(spec, start=start, stop=stop, loops=loops)
                        errors, relative = [], []
                        for item, expected in zip(items, reference_features[name]):
                            full = item["full"]
                            actual = wrapper(
                                full["pixel_values"].cuda(), full["image_grid_thw"].cuda()
                            ).pooler_output
                            expected = expected.cuda()
                            torch.testing.assert_close(actual, expected, atol=5e-4, rtol=5e-4)
                            errors.append(float((actual - expected).abs().max()))
                            relative.append(float((actual - expected).norm() / expected.norm()))
                        result["variants"][name] = {
                            "max_feature_abs_error": max(errors),
                            "max_feature_relative_error": max(relative),
                        }
                wrapper.spec = spec
                model.train()
                optimizer = make_optimizer(parameters, base)
                scheduler = make_scheduler(optimizer, base, 2)
                identity = {"family": "window_spectral_preflight_v1", "config": config, "model": metadata}
                initial = parameter_hash(parameters)
                frozen_before = metadata["adapter"]["residual_sha256"]
                torch.cuda.reset_peak_memory_stats()
                steps = []
                for step, item in enumerate(items, start=1):
                    optimizer.zero_grad(set_to_none=True)
                    batch = {k: v.cuda() for k, v in item["full"].items()}
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = answer_token_loss(model, batch)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite task loss")
                    loss.backward()
                    if not all(
                        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
                        for p in parameters.values()
                    ):
                        raise AssertionError(
                            "A trainable factor has a missing, nonfinite or zero task gradient"
                        )
                    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
                        raise AssertionError("Frozen parameters received gradients")
                    norm = torch.nn.utils.clip_grad_norm_(
                        parameters.values(), base["gradient_clip"], error_if_nonfinite=True
                    )
                    optimizer.step()
                    scheduler.step()
                    steps.append(
                        {"step": step, "task_loss": float(loss.detach()), "gradient_norm": float(norm)}
                    )
                    print(json.dumps(steps[-1]), flush=True)
                optimizer.zero_grad(set_to_none=True)
                if parameter_hash(parameters) == initial:
                    raise AssertionError("Optimizer did not update the adapters")
                # The residual is frozen even though its value was reparameterized at initialization.
                residuals = {
                    n: wrapper.original.get_submodule(n).get_base_layer().weight
                    for n in metadata["adapter"]["targets"]
                }
                if parameter_hash(residuals) != frozen_before:
                    raise AssertionError("Frozen PiSSA residual changed during training")
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    expected_loss = float(answer_token_loss(model, batch))
                save_checkpoint(
                    checkpoint_path,
                    parameters,
                    optimizer,
                    scheduler,
                    {"step": 2, "purpose": "bounded_preflight"},
                    identity,
                )
                trained_hash = parameter_hash(parameters)
                result.update(
                    optimizer_updates=2,
                    steps=steps,
                    adapters_updated=True,
                    frozen_residual_unchanged=True,
                    trainable_parameters=sum(p.numel() for p in parameters.values()),
                    all_factor_gradients_finite_and_nonzero=True,
                    memory=memory_snapshot(torch.device("cuda:0")),
                    checkpoint=str(checkpoint_path),
                )
                atomic_json(output, result)
            del model, wrapper, parameters, optimizer, scheduler, loss, batch, residuals
            gc.collect()
            torch.cuda.empty_cache()
            print("Reloading the initialization artifact and trained adapter checkpoint", flush=True)
            with runtime(config) as (restored_model, _wrapper, restored_parameters, restored_metadata):
                if restored_metadata != metadata:
                    raise AssertionError(
                        "Fresh runtime identity differs after reconstructing the PiSSA residual"
                    )
                saved = read_checkpoint(checkpoint_path)
                if saved["identity"] != identity:
                    raise AssertionError("Checkpoint identity mismatch")
                restore_parameters(restored_parameters, saved["parameters"])
                if parameter_hash(restored_parameters) != trained_hash:
                    raise AssertionError("Trained parameter reload differs")
                restored_model.train()
                batch = {k: v.cuda() for k, v in items[-1]["full"].items()}
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    actual_loss = float(answer_token_loss(restored_model, batch))
                if actual_loss != expected_loss:
                    raise AssertionError(f"Task loss differs after reload: {actual_loss} vs {expected_loss}")
                result.update(
                    status="complete",
                    reload_task_loss=actual_loss,
                    reload_loss_exact=True,
                    reload_parameters_exact=True,
                    seconds=time.perf_counter() - started,
                )
                atomic_json(output, result)
                print(
                    json.dumps({k: v for k, v in result.items() if k not in {"metadata", "config"}}),
                    flush=True,
                )
    except Exception as error:
        result.update(
            status="failed", error=f"{type(error).__name__}: {error}", seconds=time.perf_counter() - started
        )
        atomic_json(output, result)
        raise


if __name__ == "__main__":
    main()
