#!/usr/bin/env python3
"""Read-only gate-collapse and same-checkpoint loop-bypass diagnostics on dev."""

import argparse
import copy
import hashlib
import json
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoProcessor

from experiments.gru_gating.runtime import gpu_lock, runtime
from looped_vision.evaluation import evaluate, paired_image_bootstrap, score_predictions
from looped_vision.gqa_data import VQADataset, file_hash, make_loader, read_manifest
from looped_vision.model_runtime import ROOT, parameter_hash
from looped_vision.trainer import atomic_json, read_checkpoint, restore_parameters


class ConstantGate(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, current, delta, state=None):
        return current.new_full((len(current), 1), self.value), None


@contextmanager
def intervention(wrapper, *, loops=None, constant=None):
    original_spec, original_gate = wrapper.spec, wrapper.gate
    wrapper.spec = replace(original_spec, loops=loops or original_spec.loops, diagnostics=False)
    if constant is not None:
        wrapper.gate = ConstantGate(constant)
    try:
        yield
    finally:
        wrapper.spec, wrapper.gate = original_spec, original_gate


def distribution(values):
    values = torch.as_tensor(values).detach().float().cpu().reshape(-1)
    if not len(values) or not torch.isfinite(values).all():
        raise ValueError("Expected nonempty finite diagnostic values")
    probabilities = [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]
    quantiles = torch.quantile(values, torch.tensor(probabilities)).tolist()
    return {
        "count": len(values),
        "mean": values.mean().item(),
        "std": values.std(unbiased=False).item(),
        "quantiles": {str(p): q for p, q in zip(probabilities, quantiles, strict=True)},
        "fraction_below": {
            str(t): (values < t).float().mean().item() for t in [0.001, 0.01, 0.05, 0.1, 0.15, 0.2, 0.5]
        },
        "fraction_above": {str(t): (values > t).float().mean().item() for t in [0.5, 0.9, 0.99]},
    }


def feature_distance(normal, skipped):
    a, b = normal.detach().float(), skipped.detach().float()
    ab, bb = a.bfloat16(), b.bfloat16()
    return {
        "relative_l2": ((a - b).norm() / b.norm().clamp_min(1e-30)).item(),
        "cosine": F.cosine_similarity(a, b, dim=-1).mean().item(),
        "max_abs": (a - b).abs().max().item(),
        "bf16_equal_fraction": (ab == bb).float().mean().item(),
        "bf16_all_equal": torch.equal(ab, bb),
    }


def vision_diagnostics(model, wrapper, records, processor, base, initial_gate, output):
    unique = list({r["image_id"]: r for r in reversed(records)}.values())
    unique = sorted(unique, key=lambda r: r["image_id"])
    dataset = VQADataset(unique, processor, base)
    gates, initial_gates, images = [], [], []
    original_spec = wrapper.spec
    wrapper.spec = replace(original_spec, diagnostics=True)

    def capture(_module, args, result):
        current, delta = args[:2]
        gate, _state = result
        initial, _ = initial_gate(current, delta)
        gates.append(gate.detach().flatten().cpu())
        initial_gates.append(initial.detach().flatten().cpu())

    hook = wrapper.gate.register_forward_hook(capture)
    zero_verified = False
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for index, item in enumerate(make_loader(dataset, base, shuffle=False)):
                batch = item["full"]
                pixels, grid = batch["pixel_values"].cuda(), batch["image_grid_thw"].cuda()
                normal = model.model.visual(pixels, grid_thw=grid).pooler_output
                diagnostics = dict(wrapper.last_diagnostics[0])
                with intervention(wrapper, loops=1):
                    skipped = model.model.visual(pixels, grid_thw=grid).pooler_output
                zero_error = None
                if not zero_verified:
                    with intervention(wrapper, constant=0.0):
                        zero = model.model.visual(pixels, grid_thw=grid).pooler_output
                    torch.testing.assert_close(zero, skipped, atol=1e-5, rtol=1e-5)
                    zero_error = (zero - skipped).abs().max().item()
                    zero_verified = True
                diagnostics.update(
                    question_id=item["id"],
                    image_id=unique[index]["image_id"],
                    gate_std=gates[-1].std(unbiased=False).item(),
                    accepted_fraction_of_candidate=diagnostics["actual_update_norm"]
                    / max(diagnostics["candidate_update_norm"], 1e-30),
                    actual_update_over_hidden=diagnostics["actual_update_norm"]
                    / max(diagnostics["hidden_norm"], 1e-30),
                    candidate_update_over_hidden=diagnostics["candidate_update_norm"]
                    / max(diagnostics["hidden_norm"], 1e-30),
                    merged_features=feature_distance(normal, skipped),
                )
                if zero_error is not None:
                    diagnostics["zero_gate_vs_bypass_max_abs"] = zero_error
                images.append(diagnostics)
                if (index + 1) % 100 == 0 or index + 1 == len(unique):
                    print(
                        json.dumps({"stage": "vision", "images": index + 1, "total": len(unique)}), flush=True
                    )
        gate_values, initial_values = torch.cat(gates), torch.cat(initial_gates)
        atomic_json(output / "per_image.json", images)
        torch.save(
            {
                "images": [r["image_id"] for r in images],
                "gates": gates,
                "initial_gate_on_trained_features": initial_gates,
            },
            output / "gate_values.pt",
        )
        return {
            "images": len(unique),
            "trained_gate": distribution(gate_values),
            "initial_gate_on_same_trained_features": distribution(initial_values),
            "learned_minus_initial_mean": (gate_values - initial_values).mean().item(),
            "learned_minus_initial_mean_abs": (gate_values - initial_values).abs().mean().item(),
            "per_image_mean_gate": distribution([r["gate_mean"] for r in images]),
            "within_image_gate_std": distribution([r["gate_std"] for r in images]),
            "accepted_fraction_of_candidate": distribution(
                [r["accepted_fraction_of_candidate"] for r in images]
            ),
            "actual_update_over_hidden": distribution([r["actual_update_over_hidden"] for r in images]),
            "candidate_update_over_hidden": distribution([r["candidate_update_over_hidden"] for r in images]),
            "merged_feature_relative_l2": distribution([r["merged_features"]["relative_l2"] for r in images]),
            "merged_feature_cosine": distribution([r["merged_features"]["cosine"] for r in images]),
            "merged_bf16_equal_fraction": distribution(
                [r["merged_features"]["bf16_equal_fraction"] for r in images]
            ),
            "images_with_identical_bf16_merged_features": sum(
                r["merged_features"]["bf16_all_equal"] for r in images
            ),
            "zero_gate_matches_bypass_verified": zero_verified,
        }
    finally:
        hook.remove()
        wrapper.spec = original_spec


def compare_predictions(records, normal, counter):
    a = {r["questionId"]: r["prediction"] for r in normal}
    b = {r["questionId"]: r["prediction"] for r in counter}
    return {
        "questions": len(records),
        "same_answer": sum(a[r["id"]] == b[r["id"]] for r in records),
        "different_answer": sum(a[r["id"]] != b[r["id"]] for r in records),
        "normal_only_correct": sum(a[r["id"]] == r["answer"] and b[r["id"]] != r["answer"] for r in records),
        "counter_only_correct": sum(b[r["id"]] == r["answer"] and a[r["id"]] != r["answer"] for r in records),
        "paired_image_bootstrap": paired_image_bootstrap(records, normal, counter),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = ROOT / "artifacts/gru_gating/runs/100k_seed42/k2/checkpoints/samples_0100000.pt"
    initial_path = checkpoint.parents[1] / "initial.pt"
    saved, initial = read_checkpoint(checkpoint), read_checkpoint(initial_path)
    config, metadata_expected = saved["identity"]["config"], saved["identity"]["model"]
    base = config["training"]
    records = read_manifest(base["dev_manifest"], role="dev")
    normal_saved = json.loads((checkpoint.parents[1] / "dev_step_012500.json").read_text())
    processor = AutoProcessor.from_pretrained(base["model_path"], local_files_only=True)
    dataset = VQADataset(records, processor, base, include_prompt=True)
    report = {
        "status": "running",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_hash(checkpoint),
        "scope": "Read-only dev diagnostics; no optimizer, training or final/test inference",
        "counterfactual": "Same trained GRU+LoRA checkpoint, bypass its extra loop; not separately trained SFT",
        "dev_fingerprint": saved["identity"]["splits"]["dev"]["fingerprint"],
        "original_metrics": normal_saved["metrics"],
    }
    atomic_json(out / "results.json", report)
    with gpu_lock(), runtime(config) as (model, wrapper, parameters, metadata):
        if metadata != metadata_expected:
            raise ValueError("Runtime identity differs from the GRU checkpoint")
        restore_parameters(parameters, saved["parameters"])
        model.requires_grad_(False)
        model.eval()
        initial_parameter_hash = parameter_hash(parameters)
        initial_gate = copy.deepcopy(wrapper.gate)
        initial_gate.load_state_dict(
            {n.removeprefix("gate."): p for n, p in initial["parameters"].items() if n.startswith("gate.")}
        )
        initial_gate.requires_grad_(False).eval()
        weight = wrapper.gate.output.weight.detach().cpu()
        bias = wrapper.gate.output.bias.detach().cpu()
        report["conservative_gate_bounds_for_gru_state_in_minus1_plus1"] = {
            "bias": bias.item(),
            "output_weight_l1": weight.abs().sum().item(),
            "lower": (bias - weight.abs().sum()).sigmoid().item(),
            "upper": (bias + weight.abs().sum()).sigmoid().item(),
        }
        report["vision"] = vision_diagnostics(model, wrapper, records, processor, base, initial_gate, out)
        atomic_json(out / "results.json", report)
        print(
            json.dumps(
                {
                    "stage": "gate_summary",
                    "gate": report["vision"]["trained_gate"],
                    "effective_update": report["vision"]["actual_update_over_hidden"],
                }
            ),
            flush=True,
        )
        del initial_gate
        metrics, predictions = evaluate(model, processor, dataset, base, torch.device("cuda:0"), limit=16)
        report["normal_sanity_first16_predictions_identical"] = (
            predictions == normal_saved["predictions"][:16]
        )
        if not report["normal_sanity_first16_predictions_identical"]:
            raise ValueError("Normal checkpoint predictions do not reproduce saved evaluation")
        print(json.dumps({"stage": "bypass_full_dev", "questions": len(records)}), flush=True)
        started = time.perf_counter()
        with intervention(wrapper, loops=1):
            metrics, predictions = evaluate(model, processor, dataset, base, torch.device("cuda:0"))
        atomic_json(
            out / "bypass_full_dev.json",
            {"metrics": metrics, "predictions": predictions, "seconds": time.perf_counter() - started},
        )
        report["bypass_full_dev"] = {
            "metrics": metrics,
            "comparison": compare_predictions(records, normal_saved["predictions"], predictions),
        }
        atomic_json(out / "results.json", report)
        print(json.dumps({"stage": "bypass_complete", **report["bypass_full_dev"]}), flush=True)
        subset = sorted(
            records, key=lambda r: hashlib.sha256(("gru-gate-diagnostic-v1:" + r["id"]).encode()).digest()
        )[:128]
        subset_ids = {r["id"] for r in subset}
        normal_subset = [r for r in normal_saved["predictions"] if r["questionId"] in subset_ids]
        subdata = VQADataset(subset, processor, base, include_prompt=True)
        report["fixed_gate_subset"] = {
            "selection": "Answer-independent fixed hash, 128 dev questions",
            "normal_metrics": score_predictions(subset, normal_subset),
            "conditions": {},
        }
        for label, value in [
            ("fixed_initial_sigmoid_minus2", torch.tensor(-2.0).sigmoid().item()),
            ("fully_open_gate", 1.0),
        ]:
            print(json.dumps({"stage": label, "questions": len(subset)}), flush=True)
            with intervention(wrapper, constant=value):
                metrics, predictions = evaluate(model, processor, subdata, base, torch.device("cuda:0"))
            atomic_json(
                out / f"{label}.json", {"metrics": metrics, "predictions": predictions, "gate": value}
            )
            report["fixed_gate_subset"]["conditions"][label] = {
                "gate": value,
                "metrics": metrics,
                "comparison": compare_predictions(subset, normal_subset, predictions),
            }
            atomic_json(out / "results.json", report)
        if (
            parameter_hash(parameters) != initial_parameter_hash
            or file_hash(checkpoint) != report["checkpoint_sha256"]
        ):
            raise AssertionError("A parameter or source checkpoint changed during read-only diagnosis")
        report.update(status="complete", parameters_and_checkpoint_unchanged=True)
        atomic_json(out / "results.json", report)
        print(json.dumps({"stage": "complete"}), flush=True)


if __name__ == "__main__":
    main()
