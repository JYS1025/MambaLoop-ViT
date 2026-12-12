"""Train/evaluate the five reviewed controls in the verified hybrid precision."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor

from .evaluation import evaluate, paired_image_bootstrap, score_predictions
from .gqa_data import VQADataset, audit_manifests, prepare_gqa, read_manifest
from .model_runtime import CASES, ROOT, load_config, runtime
from .trainer import atomic_json, read_checkpoint, restore_parameters, train
from .training import answer_token_loss, memory_snapshot


def training_command(args):
    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    if args.case.startswith("F"):
        raise ValueError("Frozen references are evaluation-only conditions")
    records = read_manifest(config["train_manifest"], dataset_kind=config["dataset_kind"], role="train")
    dev = read_manifest(config["dev_manifest"], dataset_kind=config["dataset_kind"], role="dev")
    splits = audit_manifests(train=records, dev=dev)
    output = Path(args.output).resolve()
    if not args.resume and output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new output directory or --resume")
    processor = AutoProcessor.from_pretrained(config["model_path"], local_files_only=True)
    dataset = VQADataset(records, processor, config)
    devset = VQADataset(dev, processor, config, include_prompt=True)
    device = torch.device("cuda:0")
    with runtime(config, args.case) as (model, wrapper, parameters, metadata):
        identity = {"case": args.case, "config": config, "splits": splits, "model": metadata}
        output.mkdir(parents=True, exist_ok=True)
        existing = output / "experiment.json"
        if args.resume and existing.exists() and json.loads(existing.read_text()) != identity:
            raise ValueError("Resume output directory belongs to another experiment")
        if not existing.exists():
            atomic_json(output / "experiment.json", identity)

        def loss_function(item):
            batch = {k: v.to(device, non_blocking=True) for k, v in item["full"].items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return answer_token_loss(model, batch)

        def validate(state):
            metrics, _ = evaluate(
                model, processor, devset, config, device, generate=False, limit=config["eval_loss_samples"]
            )
            atomic_json(
                output / f"dev_loss_step_{state['step']:06d}.json", {"state": state, "metrics": metrics}
            )

        def evaluate_epoch(state):
            started = time.perf_counter()
            metrics, predictions = evaluate(model, processor, devset, config, device)
            metrics["evaluation_seconds"] = time.perf_counter() - started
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
            config,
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
            "case": args.case,
            "dataset_kind": config["dataset_kind"],
            "state": state,
            "trainable_parameters": metadata["trainable_parameters"],
            "memory": memory_snapshot(device),
            "best_checkpoint": str(output / "checkpoints/best.pt")
            if state["best_dev_accuracy"] is not None
            else None,
            "latest_checkpoint": str(output / "checkpoints/latest.pt"),
        }
        if wrapper.gate is not None and hasattr(wrapper.gate, "logit"):
            summary["final_scalar_gate"] = float(wrapper.gate.logit.detach().sigmoid())
        atomic_json(output / "summary.json", summary)
        print(json.dumps(summary), flush=True)


def evaluation_command(args):
    saved = read_checkpoint(args.checkpoint) if args.checkpoint else None
    if saved:
        config = saved["identity"]["config"]
        case = saved["identity"]["case"]
    else:
        if args.case not in {"F0", "F1", "F2", "F3"}:
            raise ValueError("Supply a checkpoint or a frozen reference case F0–F3")
        config, case = load_config(args.config), args.case
    records = read_manifest(args.manifest, dataset_kind=config["dataset_kind"], role=args.role)
    audited = audit_manifests(evaluation=records)["evaluation"]
    if saved:
        splits = saved["identity"]["splits"]
        if args.role == "dev":
            if audited["fingerprint"] != splits["dev"]["fingerprint"]:
                raise ValueError("Dev data differs from the training run")
        else:
            for split in splits.values():
                for field in ["question_ids", "image_ids", "image_hashes"]:
                    if set(audited[field]) & set(split[field]):
                        raise ValueError(f"Final evaluation overlaps training/development {field}")
    processor = AutoProcessor.from_pretrained(config["model_path"], local_files_only=True)
    dataset = VQADataset(records, processor, config, include_prompt=True)
    with runtime(config, case) as (model, _wrapper, parameters, metadata):
        if saved:
            if metadata != saved["identity"]["model"]:
                raise ValueError("Model, initialization, precision, environment or source changed")
            restore_parameters(parameters, saved["parameters"])
        start = time.perf_counter()
        metrics, predictions = evaluate(model, processor, dataset, config, torch.device("cuda:0"))
        atomic_json(
            args.output,
            {
                "case": case,
                "role": args.role,
                "dataset_kind": config["dataset_kind"],
                "checkpoint": str(Path(args.checkpoint).resolve()) if args.checkpoint else None,
                "manifest_fingerprint": audited["fingerprint"],
                "metrics": metrics,
                "predictions": predictions,
                "seconds": time.perf_counter() - start,
                "memory": memory_snapshot(torch.device("cuda:0")),
            },
        )
        # This simple list can also be consumed by the official GQA evaluator.
        export = [{"questionId": p["questionId"], "prediction": p["prediction"]} for p in predictions]
        atomic_json(Path(args.output).with_suffix(".gqa_predictions.json"), export)
        print(json.dumps(metrics), flush=True)


def compare_command(args):
    records = read_manifest(args.manifest, dataset_kind=args.dataset_kind, role="final")
    files = [json.loads(Path(p).read_text()) for p in [args.a, args.b]]
    fingerprint = audit_manifests(evaluation=records)["evaluation"]["fingerprint"]
    if any(f.get("manifest_fingerprint") != fingerprint or f.get("role") != "final" for f in files):
        raise ValueError("Comparisons require the identical locked final manifest")
    result = paired_image_bootstrap(
        records, files[0]["predictions"], files[1]["predictions"], repeats=args.repeats, seed=args.seed
    )
    result.update(
        a_metrics=score_predictions(records, files[0]["predictions"]),
        b_metrics=score_predictions(records, files[1]["predictions"]),
    )
    atomic_json(args.output, result)


def analysis_command(args):
    saved = read_checkpoint(args.checkpoint)
    config, case = saved["identity"]["config"], saved["identity"]["case"]
    records = read_manifest(args.manifest, dataset_kind=config["dataset_kind"], role="dev")
    fingerprint = audit_manifests(dev=records)["dev"]["fingerprint"]
    if fingerprint != saved["identity"]["splits"]["dev"]["fingerprint"]:
        raise ValueError("Gate analysis requires the recorded development manifest")
    processor = AutoProcessor.from_pretrained(config["model_path"], local_files_only=True)
    dataset = VQADataset(records, processor, config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    items = []
    with runtime(config, case) as (model, wrapper, parameters, metadata):
        if metadata != saved["identity"]["model"]:
            raise ValueError("Model/initialization/environment/source changed")
        restore_parameters(parameters, saved["parameters"])
        model.eval()
        wrapper.spec = replace(wrapper.spec, diagnostics=True)
        maps = []
        handle = (
            wrapper.gate.register_forward_hook(
                lambda _m, _i, out: maps.append(out[0].detach().float().cpu().numpy().copy())
            )
            if wrapper.gate is not None
            else None
        )
        try:
            for i in range(min(args.limit, len(dataset))):
                encoded = dataset[i]["full"]
                h, w = encoded["image_grid_thw"][0, 1:].tolist()
                maps.clear()
                with torch.inference_mode():
                    model.model.visual(
                        encoded["pixel_values"].cuda(), grid_thw=encoded["image_grid_thw"].cuda()
                    )
                values = (
                    np.stack(maps).reshape(-1, h, w)
                    if maps
                    else np.ones((wrapper.spec.loops - 1, h, w), dtype=np.float32)
                )
                np.savez_compressed(output / f"image_{i:04d}.npz", gates=values)
                for loop, value in enumerate(values, 1):
                    Image.fromarray(np.rint(np.clip(value, 0, 1) * 255).astype(np.uint8)).resize(
                        (w * 8, h * 8), Image.Resampling.NEAREST
                    ).save(output / f"image_{i:04d}_update_{loop}.png")
                items.append(
                    {
                        "questionId": records[i]["id"],
                        "image_id": records[i]["image_id"],
                        "grid": [h, w],
                        "diagnostics": wrapper.last_diagnostics,
                        "array": f"image_{i:04d}.npz",
                    }
                )
        finally:
            if handle:
                handle.remove()
    atomic_json(
        output / "analysis.json",
        {
            "case": case,
            "manifest_fingerprint": fingerprint,
            "png_encoding": "Absolute gate intensity: black=0, white=1; nearest-neighbor resize",
            "items": items,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare-gqa", help="Select metadata from local official balanced annotations")
    for name in ["train-questions", "dev-questions", "test-questions", "images", "output"]:
        prepare.add_argument("--" + name, required=True)
    for name, default in [("train-size", 10000), ("dev-size", 1000), ("test-size", 2000), ("seed", 42)]:
        prepare.add_argument("--" + name, type=int, default=default)
    prepare.add_argument(
        "--plan-only",
        action="store_true",
        help="Write selected paths before downloading images; trainer still verifies actual bytes",
    )
    prepare.set_defaults(function=prepare_gqa)

    training = sub.add_parser("train", help="Train one fresh condition; final data is not an input")
    training.add_argument("--config", default=str(ROOT / "configs/gqa_pilot.json"))
    training.add_argument("--case", choices=list(CASES), required=True)
    training.add_argument("--output", required=True)
    training.add_argument("--seed", type=int)
    training.add_argument("--resume")
    training.add_argument(
        "--stop-after-updates", type=int, help="Graceful checkpointed stop without changing the schedule"
    )
    training.set_defaults(function=training_command)

    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("--checkpoint")
    evaluation.add_argument("--config", default=str(ROOT / "configs/gqa_pilot.json"))
    evaluation.add_argument("--case", choices=list(CASES), default="F0")
    evaluation.add_argument("--manifest", required=True)
    evaluation.add_argument("--role", choices=["dev", "final"], required=True)
    evaluation.add_argument("--output", required=True)
    evaluation.set_defaults(function=evaluation_command)

    compare = sub.add_parser("compare")
    for name in ["manifest", "a", "b", "output"]:
        compare.add_argument("--" + name, required=True)
    compare.add_argument("--dataset-kind", default="gqa")
    compare.add_argument("--repeats", type=int, default=2000)
    compare.add_argument("--seed", type=int, default=42)
    compare.set_defaults(function=compare_command)
    analysis = sub.add_parser(
        "analyze", help="Export development-image raster gate maps and loop diagnostics"
    )
    for name in ["checkpoint", "manifest", "output"]:
        analysis.add_argument("--" + name, required=True)
    analysis.add_argument("--limit", type=int, default=8)
    analysis.set_defaults(function=analysis_command)
    args = parser.parse_args()
    if getattr(args, "stop_after_updates", None) is not None and args.stop_after_updates < 1:
        parser.error("--stop-after-updates must be positive")
    if getattr(args, "seed", None) is not None and not 0 <= args.seed < 2**32 - 202:
        parser.error("Seed is outside the supported range")
    if getattr(args, "limit", 1) < 1:
        parser.error("--limit must be positive")
    args.function(args)


if __name__ == "__main__":
    main()
