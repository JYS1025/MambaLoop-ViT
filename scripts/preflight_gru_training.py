#!/usr/bin/env python3
"""Check actual frozen-NF4 Qwen task gradients for K2/K3 before long GRU runs."""

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoProcessor

from experiments.gru_gating.config import load_config
from experiments.gru_gating.runtime import gpu_lock, runtime
from experiments.window_spectral.cli import selected_train_records
from looped_vision.gqa_data import EpochOrder, VQADataset
from looped_vision.model_runtime import ROOT, parameter_hash
from looped_vision.trainer import atomic_json, make_optimizer
from looped_vision.training import answer_token_loss, memory_snapshot


def check_condition(config, baseline_identity):
    base = config["training"]
    records = selected_train_records(base, config["train_limit"])
    indices = list(EpochOrder(len(records), base["seed"]))[:2]
    processor = AutoProcessor.from_pretrained(base["model_path"], local_files_only=True)
    dataset = VQADataset(records, processor, base)
    items = [dataset[index] for index in indices]
    with runtime(config) as (model, wrapper, parameters, metadata):
        if metadata["initial_lora_sha256"] != baseline_identity["model"]["initial_trainable_sha256"]:
            raise AssertionError("GRU did not inherit the baseline's exact initial LoRA tensors")
        if metadata["trainable_parameters"] != 3507329:
            raise AssertionError("Unexpected LoRA + GRU parameter count")
        gate_parameters = {n: p for n, p in parameters.items() if n.startswith("gate.")}
        initial_gate = parameter_hash(gate_parameters)
        gate_diagnostics = []

        def capture(_module, _inputs, output):
            gate, state = output
            g = gate.detach()
            gate_diagnostics.append(
                {
                    "mean": g.mean().item(),
                    "min": g.min().item(),
                    "max": g.max().item(),
                    "state_norm": state.detach().norm().item(),
                }
            )
            if not torch.isfinite(g).all() or not torch.isfinite(state).all():
                raise FloatingPointError("Nonfinite GRU state/gate")
            if not torch.all((g >= 0) & (g <= 1)):
                raise AssertionError("Gate outside [0,1]")

        hook = wrapper.gate.register_forward_hook(capture)
        model.train()
        optimizer = make_optimizer(parameters, base)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        losses = []
        for item in items:
            batch = {name: value.to("cuda:0") for name, value in item["full"].items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = answer_token_loss(model, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite VQA task loss")
            (loss / len(items)).backward()
            losses.append(loss.detach().item())
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        for name, parameter in parameters.items():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise AssertionError(f"Disconnected/nonfinite task gradient: {name}")
        if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
            raise AssertionError("A frozen parameter received a task gradient")
        gradients = {name: parameter.grad.norm().item() for name, parameter in gate_parameters.items()}
        if gradients["gate.input.weight"] <= 0 or gradients["gate.output.weight"] <= 0:
            raise AssertionError("GRU projections have zero task gradients")
        recurrent = gradients["gate.cell.weight_hh"]
        if (recurrent > 0) != (config["loop"]["loops"] == 3):
            raise AssertionError("Unexpected K2/K3 recurrent-memory gradient")
        torch.nn.utils.clip_grad_norm_(parameters.values(), base["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        if parameter_hash(gate_parameters) == initial_gate:
            raise AssertionError("Optimizer did not update the GRU gate")
        memory = memory_snapshot(torch.device("cuda:0"))
        if memory["peak_reserved_gib"] > 18:
            raise RuntimeError("Preflight leaves too little GPU memory headroom")
        hook.remove()
        result = {
            "validated": True,
            "loop": config["loop"],
            "question_ids": [i["id"] for i in items],
            "answer_nll": losses,
            "forward_backward_seconds": seconds,
            "gate_grad_norms": gradients,
            "gate_diagnostics": gate_diagnostics,
            "memory": memory,
            "trainable_parameters": metadata["trainable_parameters"],
            "initial_lora_sha256": metadata["initial_lora_sha256"],
            "initial_gate_sha256": metadata["initial_gate_sha256"],
            "precision": metadata["precision"],
            "optimizer_updates_gate": True,
            "frozen_parameters_have_no_grad": True,
        }
    del model, wrapper, parameters, gate_parameters, optimizer, batch, loss
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads(
        (ROOT / "artifacts/window_spectral/runs/staged_100k_seed42/primary/experiment.json").read_text()
    )
    report = {"status": "running", "cases": {}, "optimizer_updates_are_discarded": True}
    atomic_json(args.output, report)
    with gpu_lock():
        for k in (2, 3):
            config = load_config(ROOT / f"experiments/gru_gating/configs/gru_k{k}_100k.json")
            print(f"Checking real Qwen/NF4/FP32 GRU K={k}", flush=True)
            report["cases"][f"k{k}"] = check_condition(config, baseline)
            atomic_json(args.output, report)
            print(json.dumps(report["cases"][f"k{k}"]), flush=True)
    report["status"] = "complete"
    atomic_json(args.output, report)


if __name__ == "__main__":
    main()
