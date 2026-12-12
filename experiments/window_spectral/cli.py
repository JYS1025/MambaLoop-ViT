"""Train/evaluate matched vision-window experiments; no automatic queue submission."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from transformers import AutoProcessor

from looped_vision.evaluation import evaluate
from looped_vision.gqa_data import VQADataset, audit_manifests, read_manifest
from looped_vision.trainer import atomic_json, read_checkpoint, restore_parameters, train
from looped_vision.training import answer_token_loss, memory_snapshot

from .config import load_config
from .runtime import gpu_lock, runtime


def selected_train_records(base, limit):
    records = read_manifest(base["train_manifest"], dataset_kind=base["dataset_kind"], role="train")
    if limit is None:
        return records
    if limit > len(records):
        raise ValueError("train_limit exceeds the available training data")
    # Label-independent and identical across all loop and initialization controls.
    return sorted(records, key=lambda r: hashlib.sha256(f"window-pilot-v1:{r['id']}".encode()).digest())[
        :limit
    ]


def training_command(args):
    config = load_config(args.config)
    base = config["training"]
    records = selected_train_records(base, config["train_limit"])
    dev = read_manifest(base["dev_manifest"], dataset_kind=base["dataset_kind"], role="dev")
    # Check the complete parent training split too, not only the selected subset.
    parent = read_manifest(base["train_manifest"], dataset_kind=base["dataset_kind"], role="train")
    audit_manifests(train=parent, dev=dev)
    splits = audit_manifests(train=records, dev=dev)
    output = Path(args.output).resolve()
    if not args.resume and output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh output directory or explicitly resume")
    processor = AutoProcessor.from_pretrained(base["model_path"], local_files_only=True)
    dataset = VQADataset(records, processor, base)
    devset = VQADataset(dev, processor, base, include_prompt=True)
    device = torch.device("cuda:0")
    with gpu_lock(), runtime(config) as (model, _wrapper, parameters, metadata):
        identity = {"family": "window_spectral_v1", "config": config, "splits": splits, "model": metadata}
        existing = output / "experiment.json"
        if args.resume and existing.exists() and json.loads(existing.read_text()) != identity:
            raise ValueError("Resume output belongs to a different experiment or initialization artifact")
        if not existing.exists():
            atomic_json(existing, identity)

        def loss_function(item):
            batch = {k: v.to(device, non_blocking=True) for k, v in item["full"].items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return answer_token_loss(model, batch)

        def validate(state):
            metrics, _ = evaluate(
                model, processor, devset, base, device, generate=False, limit=base["eval_loss_samples"]
            )
            atomic_json(
                output / f"dev_loss_step_{state['step']:06d}.json", {"state": state, "metrics": metrics}
            )

        def evaluate_epoch(state):
            metrics, predictions = evaluate(model, processor, devset, base, device)
            atomic_json(
                output / f"dev_step_{state['step']:06d}.json",
                {"state": state, "metrics": metrics, "predictions": predictions},
            )
            return metrics

        torch.cuda.reset_peak_memory_stats()
        state = train(
            model,
            parameters,
            dataset,
            base,
            output,
            identity,
            loss_function,
            device=device,
            resume=args.resume,
            stop_after_updates=args.stop_after_updates,
            validate=validate,
            evaluate_epoch=evaluate_epoch,
        )
        summary = {
            "state": state,
            "trainable_parameters": metadata["trainable_parameters"],
            "memory": memory_snapshot(device),
            "loop": config["loop"],
            "initialization": config["adapter"]["initialization"],
        }
        atomic_json(output / "summary.json", summary)
        print(json.dumps(summary), flush=True)


def evaluation_command(args):
    saved = read_checkpoint(args.checkpoint)
    if saved["identity"].get("family") != "window_spectral_v1":
        raise ValueError("Use the legacy runner for legacy checkpoints")
    config = saved["identity"]["config"]
    base = config["training"]
    records = read_manifest(args.manifest, dataset_kind=base["dataset_kind"], role=args.role)
    audit = audit_manifests(evaluation=records)["evaluation"]
    if args.role == "dev":
        if audit["fingerprint"] != saved["identity"]["splits"]["dev"]["fingerprint"]:
            raise ValueError("Development manifest differs from the recorded split")
    else:
        # Exclude every parent train image, including images outside the pilot.
        parent = read_manifest(base["train_manifest"], dataset_kind=base["dataset_kind"], role="train")
        dev = read_manifest(base["dev_manifest"], dataset_kind=base["dataset_kind"], role="dev")
        audit_manifests(train=parent, dev=dev, final=records)
    processor = AutoProcessor.from_pretrained(base["model_path"], local_files_only=True)
    dataset = VQADataset(records, processor, base, include_prompt=True)
    with gpu_lock(), runtime(config) as (model, _wrapper, parameters, metadata):
        if metadata != saved["identity"]["model"]:
            raise ValueError("Code, model, initialization artifact or precision differs from checkpoint")
        restore_parameters(parameters, saved["parameters"])
        started = time.perf_counter()
        metrics, predictions = evaluate(model, processor, dataset, base, torch.device("cuda:0"))
        result = {
            "role": args.role,
            "metrics": metrics,
            "predictions": predictions,
            "manifest_fingerprint": audit["fingerprint"],
            "seconds": time.perf_counter() - started,
            "memory": memory_snapshot(torch.device("cuda:0")),
        }
        atomic_json(args.output, result)
        atomic_json(
            Path(args.output).with_suffix(".gqa_predictions.json"),
            [{"questionId": p["questionId"], "prediction": p["prediction"]} for p in predictions],
        )
        print(json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--config", required=True)
    training.add_argument("--output", required=True)
    training.add_argument("--resume")
    training.add_argument("--stop-after-updates", type=int)
    training.set_defaults(function=training_command)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--checkpoint", required=True)
    evaluation.add_argument("--manifest", required=True)
    evaluation.add_argument("--role", choices=["dev", "final"], required=True)
    evaluation.add_argument("--output", required=True)
    evaluation.set_defaults(function=evaluation_command)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
