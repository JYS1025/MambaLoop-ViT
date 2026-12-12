#!/usr/bin/env python3
"""Summarize completed controls and audit saved gate optimizer gradients."""

import argparse
import json
import math
from pathlib import Path

import torch

from looped_vision.gates import TokenLSTMGate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("reports/baseline_smoke"))
    args = parser.parse_args()
    summary = json.loads((args.directory / "summary.json").read_text())
    audit = {}
    for case in summary["cases"]:
        if case["status"] != "complete":
            raise ValueError("Cannot summarize an incomplete run")
        if case["spec"]["method"] != "lstm":
            continue
        saved = torch.load(case["checkpoint"], map_location="cpu", weights_only=True)
        hidden_size = saved["gate"]["input.weight"].shape[1] // 2
        gate = TokenLSTMGate(hidden_size, case["spec"]["gate_width"], case["spec"]["gate_bias"])
        gate.load_state_dict(saved["gate"])
        ids = saved["optimizer"]["param_groups"][0]["params"]
        moments = {}
        for (name, _), index in zip(gate.named_parameters(), ids):
            state = saved["optimizer"]["state"][index]
            moments[name] = state["exp_avg"].float().norm().item()
        if moments["input.weight"] <= 0 or moments["cell.weight_ih"] <= 0:
            raise AssertionError("Input projection or LSTM input matrix had no gradient history")
        if case["spec"]["loops"] >= 3 and moments["cell.weight_hh"] <= 0:
            raise AssertionError("K>=3 did not exercise LSTM recurrent weights")
        if not all(math.isfinite(v) for v in moments.values()):
            raise AssertionError("Nonfinite optimizer gradient moment")
        audit[case["name"]] = {
            "adam_first_moment_l2_by_parameter": moments,
            "interpretation": "Nonzero first moment establishes gradient history, not a raw per-step gradient norm.",
        }
    (args.directory / "gradient_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    lines = [
        "Qwen3.5 depth-recurrence controls — completed smoke experiment",
        "",
        f"Dataset: {summary['dataset_kind']}",
        "This run validates the implementation. It is not a GQA/TextVQA benchmark.",
        f"Model: {summary['config']['model_repo']} @ {summary['config']['model_revision']}",
        f"Transformers: {summary['transformers']} @ {summary['transformers_commit']}",
        f"PyTorch: {summary['torch']}; CUDA runtime: {summary['cuda_runtime']}; GPU: {summary['gpu']}",
        f"Optional kernels: {summary['optional_kernels']}",
        f"Seed: {summary['config']['seed']}; resolution budget: {summary['config']['image_resolution']}",
        f"Train/validation examples: {len(summary['dataset_split']['train'])}/{len(summary['dataset_split']['validation'])}",
        "",
        "K=1 equivalence:",
        json.dumps(summary["k1_equivalence"], indent=2),
        "",
        "Method          Params  Steps    NLL before    NLL after    EM     Peak allocated / reserved GiB",
    ]
    for case in summary["cases"]:
        peak = case["overall_peak"]
        lines.append(
            f"{case['name']:14} {case['trainable_parameters']:7,} {case['training']['optimizer_steps']:6}"
            f" {case['before']['answer_nll']:13.6f} {case['after']['answer_nll']:12.6f}"
            f" {case['after']['exact_match']:6.1%} {peak['peak_allocated_gib']:11.3f} / {peak['peak_reserved_gib']:.3f}"
        )
    lines += [
        "",
        "Interpretation and limits:",
        "- Original/naive are frozen references: there is no optimizer for them.",
        f"- LSTM controls receive the same {summary['config']['train_steps']}-step budget, trained separately per K.",
        "- All validation colors are easy; saturated exact match cannot establish a method advantage.",
        "- NLL supervises answer tokens plus the first end-of-turn token, excluding template suffixes.",
        "- NLL changes alone on four synthetic validation examples are not evidence of research improvement.",
        "- At K=2 the LSTM has one call; recurrent hidden weights have zero gradient as expected.",
        "- At K=3 recurrent-weight gradient history is checked in gradient_audit.json.",
        "- Native masked CE and answer-position-only CE are compared in k1_equivalence.",
        "- Peak measurements apply to this input/token budget, cache setting, and checkpointing setup only.",
        "- Runtime uses the upstream PyTorch fallback unless the optional-kernel fields say otherwise.",
        "- Forward latency is a three-repeat smoke measurement, not a statistically stable speed comparison.",
        "- FLOPs, large-dataset evaluation, multiple seeds, and the proposed Mamba gate remain future work.",
        "",
        "Reproduce:",
        ".venv/bin/python -m looped_vision.experiment --config configs/baseline_smoke.json",
        ".venv/bin/python scripts/summarize_baselines.py reports/baseline_smoke",
    ]
    (args.directory / "REPORT.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:25]))
    print("Saved report and gradient audit:", args.directory)


if __name__ == "__main__":
    main()
