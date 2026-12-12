"""Reproducible original/naive/LSTM controls on a pinned Qwen3.5 checkpoint."""

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import platform
import random
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from .data import assert_disjoint, make_synthetic_dataset, prepare_vqa, read_examples
from .qwen35 import LoopSpec, installed_loop
from .training import answer_token_loss, memory_snapshot, normalized_exact_match


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def evaluate(model, processor, encoded, examples, device, max_new_tokens):
    model.eval()
    losses, predictions = [], []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for (full, prompt), example in zip(encoded, examples):
            losses.append(answer_token_loss(model, move(full, device)).item())
            prompt = move(prompt, device)
            ids = model.generate(**prompt, do_sample=False, max_new_tokens=max_new_tokens, use_cache=True)
            answer = processor.tokenizer.decode(
                ids[0, prompt["input_ids"].shape[1] :], skip_special_tokens=True
            ).strip()
            predictions.append(
                {
                    "id": example["id"],
                    "target": example["answer"],
                    "prediction": answer,
                    "exact_match": normalized_exact_match(answer, example["answer"]),
                }
            )
    return {
        "answer_nll": sum(losses) / len(losses),
        "exact_match": sum(x["exact_match"] for x in predictions) / len(predictions),
        "examples": len(predictions),
    }, predictions


def benchmark_forward(model, full, device, repeats=3):
    model.eval()
    batch = move(full, device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        answer_token_loss(model, batch)
        sync(device)
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            answer_token_loss(model, batch)
            sync(device)
            times.append((time.perf_counter() - start) * 1000)
    return sum(times) / len(times)


def check_equivalence(model, full, spec, device):
    """Compare native vision, full-model logits, and sparse answer loss."""
    model.eval()
    batch = move(full, device)
    pixel = batch["pixel_values"].to(model.model.visual.dtype)
    grid = batch["image_grid_thw"]
    model_inputs = {k: v for k, v in batch.items() if k != "labels"}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        reference = model.model.visual(pixel, grid_thw=grid)
        native_logits = model(**model_inputs, use_cache=False, logits_to_keep=1).logits
        native_loss = model(**batch, use_cache=False).loss
        sparse_loss = answer_token_loss(model, batch)
        with installed_loop(model, spec) as wrapper:
            calls = []
            if wrapper.gate is not None:
                hook = wrapper.gate.register_forward_hook(lambda *_: calls.append(1))
            actual = wrapper(pixel, grid_thw=grid)
            actual_logits = model(**model_inputs, use_cache=False, logits_to_keep=1).logits
            if wrapper.gate is not None:
                hook.remove()
            if calls:
                raise AssertionError("K=1 gate was called")
        torch.testing.assert_close(actual.last_hidden_state, reference.last_hidden_state, rtol=0, atol=0)
        torch.testing.assert_close(actual.pooler_output, reference.pooler_output, rtol=0, atol=0)
        torch.testing.assert_close(actual_logits, native_logits, rtol=0, atol=0)
        torch.testing.assert_close(sparse_loss, native_loss, rtol=0.01, atol=0.01)
        return {
            "vision_max_abs_error": (actual.pooler_output - reference.pooler_output).abs().max().item(),
            "full_model_logits_max_abs_error": (actual_logits - native_logits).abs().max().item(),
            "gate_calls": len(calls),
            "native_answer_nll": native_loss.item(),
            "sparse_answer_nll": sparse_loss.item(),
            "sparse_loss_abs_error": abs(native_loss.item() - sparse_loss.item()),
        }


def train_gate(model, wrapper, encoded, config, device, log_path):
    parameters = list(wrapper.gate.parameters())
    before = {n: p.detach().cpu().clone() for n, p in wrapper.gate.named_parameters()}
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"], weight_decay=0.0)
    accumulation = config["gradient_accumulation"]
    if config["checkpoint_decoder"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    history = []
    start = time.perf_counter()
    with log_path.open("w") as log:
        for step in range(config["train_steps"]):
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for micro in range(accumulation):
                index = (step * accumulation + micro) % len(encoded)
                batch = move(encoded[index][0], device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = answer_token_loss(model, batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite task loss")
                (loss / accumulation).backward()
                loss_sum += loss.detach().item()
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            if grad_norm <= 0:
                raise AssertionError("Gate received zero gradient")
            if any(p.grad is not None for p in wrapper.original.parameters()):
                raise AssertionError("Frozen vision weights received gradients")
            if any(p.grad is not None for p in model.model.language_model.parameters()):
                raise AssertionError("Frozen language weights received gradients")
            optimizer.step()
            row = {
                "step": step + 1,
                "answer_nll": loss_sum / accumulation,
                "gate_gradient_norm_before_clip": float(grad_norm),
            }
            history.append(row)
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
    sync(device)
    delta = (
        sum(
            (p.detach().cpu() - before[n]).double().square().sum().item()
            for n, p in wrapper.gate.named_parameters()
        )
        ** 0.5
    )
    if delta == 0:
        raise AssertionError("Gate weights did not update")
    model.gradient_checkpointing_disable()
    return {
        "optimizer_steps": config["train_steps"],
        "microbatches": config["train_steps"] * accumulation,
        "seconds": time.perf_counter() - start,
        "gate_parameter_delta_l2": delta,
        "first_training_nll": history[0]["answer_nll"],
        "last_training_nll": history[-1]["answer_nll"],
        "optimizer_state": optimizer.state_dict(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline_smoke.json"))
    parser.add_argument("--train-jsonl", type=Path)
    parser.add_argument("--validation-jsonl", type=Path)
    parser.add_argument("--train-steps", type=int)
    parser.add_argument("--output-directory", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.train_steps is not None:
        config["train_steps"] = args.train_steps
    if args.output_directory is not None:
        config["output_directory"] = str(args.output_directory)
    if config["train_steps"] < 1 or config["gradient_accumulation"] < 1:
        raise ValueError("Positive train_steps and gradient_accumulation required")
    if not torch.cuda.is_available():
        raise RuntimeError("The pretrained BF16 experiment requires a CUDA device")
    device = torch.device("cuda:0")
    seed_all(config["seed"])
    if bool(args.train_jsonl) != bool(args.validation_jsonl):
        raise ValueError("Provide both train and validation JSONL manifests")
    if args.train_jsonl:
        train, validation = read_examples(args.train_jsonl), read_examples(args.validation_jsonl)
        assert_disjoint(train, validation)
        dataset_kind = "user_jsonl"
    else:
        train, validation = make_synthetic_dataset(
            config["dataset_directory"],
            config["image_resolution"],
            config["train_examples"],
            config["validation_examples"],
            config["seed"],
        )
        dataset_kind = "synthetic_color_smoke_not_a_research_benchmark"
    output = Path(config["output_directory"])
    output.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(config["model_path"], local_files_only=True)

    def encode(items):
        return [
            prepare_vqa(
                processor,
                item,
                config["image_resolution"],
                torch.device("cpu"),
                config["max_answer_tokens"],
                config["max_nonimage_tokens"],
            )
            for item in items
        ]

    encoded_train, encoded_validation = encode(train), encode(validation)
    print("Loading pinned Qwen3.5 checkpoint", flush=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        config["model_path"],
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": str(device)},
        attn_implementation="sdpa",
    )
    model.requires_grad_(False)
    model.eval()
    assert model.lm_head.weight is model.model.language_model.embed_tokens.weight
    upstream = subprocess.check_output(
        ["git", "-C", "third_party/transformers", "rev-parse", "HEAD"], text=True
    ).strip()
    upstream_lock = json.loads(Path("upstream.lock.json").read_text())["transformers"]
    if upstream != upstream_lock["commit"] or transformers.__version__ != upstream_lock["version"]:
        raise ValueError("Transformers implementation differs from upstream.lock.json")
    provenance_path = Path(config["model_path"]) / "research_provenance.json"
    provenance = json.loads(provenance_path.read_text())
    if provenance["revision"] != config["model_revision"] or provenance["repo"] != config["model_repo"]:
        raise ValueError("Checkpoint provenance does not match experiment config")
    summary = {
        "dataset_kind": dataset_kind,
        "config": config,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "transformers": transformers.__version__,
        "transformers_commit": upstream,
        "transformers_import_path": transformers.__file__,
        "gpu": torch.cuda.get_device_name(),
        "optional_kernels": {
            name: importlib.util.find_spec(name) is not None for name in ["fla", "causal_conv1d"]
        },
        "input_profiles": [
            {
                "id": item["id"],
                "sequence_length": pair[0]["input_ids"].shape[1],
                "image_grid_thw": pair[0]["image_grid_thw"].tolist(),
                "supervised_tokens": int(pair[0]["labels"].ne(-100).sum()),
            }
            for item, pair in zip(train + validation, encoded_train + encoded_validation)
        ],
        "model_provenance": provenance,
        "base_parameters": sum(p.numel() for p in model.parameters()),
        "dataset_split": {
            split: [
                {
                    "id": item["id"],
                    "image_sha256": hashlib.sha256(Path(item["image"]).read_bytes()).hexdigest(),
                }
                for item in items
            ]
            for split, items in [("train", train), ("validation", validation)]
        },
        "cases": [],
        "claim_boundary": "Synthetic runs validate implementation only; no architectural superiority claim.",
    }
    equivalence_spec = LoopSpec("lstm", 1, config["start"], config["stop"], config["gate_width"])
    summary["k1_equivalence"] = check_equivalence(model, encoded_validation[0][0], equivalence_spec, device)
    dump(output / "summary.json", summary)
    print("K=1 equivalence:", summary["k1_equivalence"], flush=True)
    for case in config["methods"]:
        seed_all(config["seed"])
        name = f"{case['method']}_k{case['loops']}"
        print("Running", name, flush=True)
        model.gradient_checkpointing_disable()
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        spec = LoopSpec(
            **case,
            start=config["start"],
            stop=config["stop"],
            gate_width=config["gate_width"],
            gate_bias=config["gate_bias"],
            checkpoint_vision=config["checkpoint_vision"],
        )
        row = {"name": name, "spec": asdict(spec), "status": "running"}
        with installed_loop(model, spec) as wrapper:
            row["total_parameters"] = sum(p.numel() for p in model.parameters())
            row["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
            row["before"], before_predictions = evaluate(
                model, processor, encoded_validation, validation, device, config["max_new_tokens"]
            )
            dump(output / f"{name}_before_predictions.json", before_predictions)
            if wrapper.gate is not None:
                row["training"] = train_gate(
                    model, wrapper, encoded_train, config, device, output / f"{name}_training.jsonl"
                )
                optimizer_state = row["training"].pop("optimizer_state")
                path = Path("artifacts/runs") / output.name / f"{name}_gate.pt"
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "spec": asdict(spec),
                        "gate": wrapper.gate.state_dict(),
                        "optimizer": optimizer_state,
                        "config": config,
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(),
                        "completed_steps": config["train_steps"],
                    },
                    path,
                )
                row["checkpoint"] = str(path)
                del optimizer_state
                row["training_peak"] = memory_snapshot(device)
            else:
                row["training"] = {
                    "optimizer_steps": 0,
                    "note": "Frozen reference has no trainable parameters",
                }
            if wrapper.gate is None:
                row["after"], predictions = dict(row["before"]), before_predictions
            else:
                row["after"], predictions = evaluate(
                    model, processor, encoded_validation, validation, device, config["max_new_tokens"]
                )
            row["vision_block_applications"] = len(wrapper.blocks) + (spec.loops - 1) * (
                spec.stop - spec.start
            )
            row["flops"] = None  # Block application counts are not FLOP measurements.
            dump(output / f"{name}_predictions.json", predictions)
            row["teacher_forced_answer_loss_forward_ms"] = benchmark_forward(
                model, encoded_validation[0][0], device
            )
            row["overall_peak"] = memory_snapshot(device)
            # Diagnostics run after timing, with detached scalar summaries.
            wrapper.spec = LoopSpec(**{**asdict(spec), "diagnostics": True})
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                answer_token_loss(model, move(encoded_validation[0][0], device))
            row["refinement_diagnostics"] = wrapper.last_diagnostics
            row["status"] = "complete"
        summary["cases"].append(row)
        dump(output / "summary.json", summary)
        print("Completed", name, row["after"], row["overall_peak"], flush=True)
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "method",
                "trainable_parameters",
                "optimizer_steps",
                "before_nll",
                "after_nll",
                "exact_match",
                "forward_ms",
                "peak_allocated_gib",
                "peak_reserved_gib",
            ],
        )
        writer.writeheader()
        for row in summary["cases"]:
            writer.writerow(
                {
                    "method": row["name"],
                    "trainable_parameters": row["trainable_parameters"],
                    "optimizer_steps": row["training"]["optimizer_steps"],
                    "before_nll": row["before"]["answer_nll"],
                    "after_nll": row["after"]["answer_nll"],
                    "exact_match": row["after"]["exact_match"],
                    "forward_ms": row["teacher_forced_answer_loss_forward_ms"],
                    **{key: row["overall_peak"][key] for key in ["peak_allocated_gib", "peak_reserved_gib"]},
                }
            )
    print("Results:", output, flush=True)


if __name__ == "__main__":
    main()
