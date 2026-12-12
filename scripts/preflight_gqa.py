#!/usr/bin/env python3
"""Validate real GQA inputs and optionally run bounded, isolated GPU debug jobs."""

import argparse
import json
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from transformers import AutoProcessor

from looped_vision.gqa_data import (
    VQADataset,
    audit_manifests,
    file_hash,
    make_loader,
    object_hash,
    read_manifest,
)
from looped_vision.model_runtime import ROOT, load_config, parameter_hash
from looped_vision.trainer import atomic_json, read_checkpoint


def distribution(values):
    return {
        "min": int(min(values)),
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "max": int(max(values)),
    }


def validate_inputs(config, output):
    final_manifest = Path(config["train_manifest"]).with_name("final.jsonl")
    splits = {
        "train": read_manifest(config["train_manifest"], role="train"),
        "dev": read_manifest(config["dev_manifest"], role="dev"),
        "final": read_manifest(final_manifest, role="final"),
    }
    audit = audit_manifests(**splits)
    image_paths = sorted({r["image"] for records in splits.values() for r in records})

    def decode(path):
        with Image.open(path) as image:
            image.load()
            return image.size

    with ThreadPoolExecutor(max_workers=8) as pool:
        dimensions = list(pool.map(decode, image_paths))
    print(
        "Fully decoded all", len(image_paths), "unique images, including final integrity checks", flush=True
    )
    processor = AutoProcessor.from_pretrained(config["model_path"], local_files_only=True)
    profile = {}
    started = time.perf_counter()
    for role in ["train", "dev"]:
        records = splits[role]
        dataset = VQADataset(records, processor, config)
        rows = []
        # CPU-only validation needs no pinned transfer buffers or CUDA context.
        for item in make_loader(dataset, {**config, "pin_memory": False}, shuffle=False):
            p = item["profile"]
            grid = p["image_grid_thw"][0]
            rows.append(
                {"index": item["index"], "id": item["id"], **p, "patches": grid[0] * grid[1] * grid[2]}
            )
            if len(rows) % 500 == 0 or len(rows) == len(records):
                print("Encoded", role, len(rows), "/", len(records), flush=True)
        profile[role] = {
            **{k: v for k, v in audit[role].items() if not isinstance(v, list)},
            "sequence_length": distribution([r["sequence_length"] for r in rows]),
            "supervised_tokens": distribution([r["supervised_tokens"] for r in rows]),
            "patches": distribution([r["patches"] for r in rows]),
            "by_type": {
                k: dict(Counter(str(r.get("types", {}).get(k, "unknown")) for r in records))
                for k in ["structural", "semantic", "detailed"]
            },
        }
        atomic_json(output / f"{role}_input_profiles.json", rows)
        # Include longest questions/targets and largest vision grids in the
        # isolated debug subset, independently of model predictions or losses.
        extreme = []
        for key in ["sequence_length", "supervised_tokens", "patches"]:
            extreme.extend(r["index"] for r in sorted(rows, key=lambda r: -r[key])[:8])
        target_size = 128 if role == "train" else 32
        indices = list(dict.fromkeys(extreme + list(range(len(records)))))[:target_size]
        (output / f"debug_{role}.jsonl").write_text("".join(json.dumps(records[i]) + "\n" for i in indices))
    report = {
        "config": config,
        "config_sha256": object_hash(config),
        "splits": profile,
        "final": {k: v for k, v in audit["final"].items() if not isinstance(v, list)},
        "final_policy": "Image identity/integrity audit only; no final model inference or accuracy",
        "image_decode": {
            "images": len(image_paths),
            "status": "all passed",
            "width": distribution([w for w, _ in dimensions]),
            "height": distribution([h for _, h in dimensions]),
        },
        "seconds": time.perf_counter() - started,
        "manifest_file_sha256": {
            "train": file_hash(config["train_manifest"]),
            "dev": file_hash(config["dev_manifest"]),
            "final": file_hash(final_manifest),
        },
    }
    atomic_json(output / "input_validation.json", report)
    debug = {
        **config,
        "train_manifest": str(output / "debug_train.jsonl"),
        "dev_manifest": str(output / "debug_dev.jsonl"),
        "epochs": 8,
        "save_interval": 20,
        "eval_interval": 25,
        "eval_loss_samples": 32,
    }
    atomic_json(output / "debug_config.json", debug)
    return report


def run_debug(config, output, updates, lstm_updates):
    debug_path = output / "debug_config.json"
    result = {
        "scope": "Isolated real-data preflight; adapters are not reused for the main pilot",
        "cases": {},
    }

    def run(label, *arguments):
        command = [sys.executable, "-m", "looped_vision.train_vqa", *map(str, arguments)]
        atomic_json(output / f"{label}.command.json", command)
        print(label, flush=True)
        with (output / f"{label}.log").open("w") as stream:
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)

    initial_loras = set()
    for case in ["P0", "P1", "P2", "P3", "P4"]:
        case_dir = output / case
        checkpoint = case_dir / "checkpoints/latest.pt"
        common = ["train", "--config", debug_path, "--case", case, "--output", case_dir]
        if checkpoint.exists():
            common += ["--resume", checkpoint]
        run(case + "_debug", *common, "--stop-after-updates", updates)
        summary = json.loads((case_dir / "summary.json").read_text())
        rows = [json.loads(line) for line in (case_dir / "training.jsonl").read_text().splitlines()][:updates]
        saved = read_checkpoint(checkpoint)
        identity = saved["identity"]["model"]
        initial_loras.add(identity["initial_lora_sha256"])
        assert len(rows) == updates and summary["state"]["step"] >= updates
        assert parameter_hash(saved["parameters"]) != identity["initial_trainable_sha256"]
        if case in {"P3", "P4"}:
            gate = {
                n.removeprefix("gate."): p for n, p in saved["parameters"].items() if n.startswith("gate.")
            }
            assert parameter_hash(gate) != identity["initial_gate_sha256"]
        if summary["memory"]["current_free_gib"] < 2:
            raise RuntimeError("Less than 2GiB of free VRAM after real-data preflight")
        restarts = {i for i in range(1, len(rows)) if rows[i]["source_epoch"] != rows[i - 1]["source_epoch"]}
        durations = [r["seconds"] for i, r in enumerate(rows) if i >= 3 and i not in restarts]
        rate = statistics.mean(durations)
        result["cases"][case] = {
            "profile_updates": updates,
            "warmup_updates_excluded": 3,
            "epoch_loader_restart_steps_excluded": [rows[i]["step"] for i in sorted(restarts)],
            "timed_updates": len(durations),
            "mean_update_seconds": rate,
            "median_update_seconds": statistics.median(durations),
            "p95_update_seconds": float(np.quantile(durations, 0.95)),
            "seconds_per_training_example": rate / config["gradient_accumulation"],
            "estimated_1250_updates_training_hours": rate * 1250 / 3600,
            "timing_scope": "Forward/backward/AdamW/DataLoader/H2D; excludes dev, checkpoint and model load",
            "summary_after_profile": summary,
            "first_answer_nll": rows[0]["answer_nll"],
            "last_answer_nll": rows[-1]["answer_nll"],
            "initial_lora_sha256": identity["initial_lora_sha256"],
        }
        atomic_json(output / "gpu_preflight.json", result)
    assert len(initial_loras) == 1
    result["identical_initial_lora_across_cases"] = True
    p4 = output / "P4"
    initial = output / "P4_initial.pt"
    if not initial.exists():
        shutil.copyfile(p4 / "checkpoints/step_000000.pt", initial)
    baseline = output / "P4_initial_dev.json"
    run(
        "P4_initial_dev",
        "evaluate",
        "--checkpoint",
        initial,
        "--manifest",
        output / "debug_dev.jsonl",
        "--role",
        "dev",
        "--output",
        baseline,
    )
    if lstm_updates > updates:
        run(
            "P4_extended",
            "train",
            "--config",
            debug_path,
            "--case",
            "P4",
            "--output",
            p4,
            "--resume",
            p4 / "checkpoints/latest.pt",
            "--stop-after-updates",
            lstm_updates,
        )
    run(
        "P4_latest_dev",
        "evaluate",
        "--checkpoint",
        p4 / "checkpoints/latest.pt",
        "--manifest",
        output / "debug_dev.jsonl",
        "--role",
        "dev",
        "--output",
        output / "P4_latest_dev.json",
    )
    run(
        "P4_gate_analysis",
        "analyze",
        "--checkpoint",
        p4 / "checkpoints/latest.pt",
        "--manifest",
        output / "debug_dev.jsonl",
        "--limit",
        4,
        "--output",
        output / "gates",
    )
    ranges = []
    for path in sorted((output / "gates").glob("*.npz")):
        with np.load(path) as array:
            gates = array["gates"]
            if gates.shape[0] != 2 or not np.isfinite(gates).all() or not ((gates >= 0) & (gates <= 1)).all():
                raise AssertionError("Invalid real-image gate map")
            ranges.append([float(gates.min()), float(gates.max())])
    result.update(
        lstm_extended_summary=json.loads((p4 / "summary.json").read_text()),
        initial_development_metrics=json.loads(baseline.read_text())["metrics"],
        latest_development_metrics=json.loads((output / "P4_latest_dev.json").read_text())["metrics"],
        no_final_model_evaluation=True,
        main_pilot_started=False,
        gate_ranges=ranges,
        source_sha256=read_checkpoint(p4 / "checkpoints/latest.pt")["identity"]["model"]["source_sha256"],
    )
    atomic_json(output / "gpu_preflight.json", result)


def verify_ready(config, output):
    ready = json.loads((output / "readiness.json").read_text())
    if ready["status"] != "ready" or ready["config_sha256"] != object_hash(config):
        raise ValueError("The main configuration has not passed preflight")
    for filename, field in [
        ("input_validation.json", "data_validation_sha256"),
        ("gpu_preflight.json", "gpu_preflight_sha256"),
    ]:
        if file_hash(output / filename) != ready[field]:
            raise ValueError("A preflight evidence file changed")
    validation = json.loads((output / "input_validation.json").read_text())
    for role, path in [
        ("train", config["train_manifest"]),
        ("dev", config["dev_manifest"]),
        ("final", str(Path(config["train_manifest"]).with_name("final.jsonl"))),
    ]:
        if file_hash(path) != validation["manifest_file_sha256"][role]:
            raise ValueError("A prepared manifest changed")
    for name, expected in ready["source_sha256"].items():
        if file_hash(ROOT / "src/looped_vision" / name) != expected:
            raise ValueError(f"Training source changed since preflight: {name}")
    audited = audit_manifests(
        train=read_manifest(config["train_manifest"], role="train"),
        dev=read_manifest(config["dev_manifest"], role="dev"),
    )
    if any(audited[s]["fingerprint"] != validation["splits"][s]["fingerprint"] for s in audited):
        raise ValueError("Prepared image bytes or metadata changed")
    print(
        "Main GQA pilot ready: input hashes, configuration and training source match preflight.", flush=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/gqa_pilot.json")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/gqa_preflight")
    parser.add_argument("--run-debug", action="store_true")
    parser.add_argument(
        "--verify-ready", action="store_true", help="Check the preparation lock without launching training"
    )
    parser.add_argument("--updates", type=int, default=20)
    parser.add_argument("--lstm-updates", type=int, default=100)
    args = parser.parse_args()
    if args.updates != 20 or not args.updates <= args.lstm_updates <= 128:
        parser.error("Use 20 profile updates and 20–128 LSTM updates")
    config, output = load_config(args.config), args.output.resolve()
    if config["dataset_kind"] != "gqa":
        parser.error("Real-data preflight requires GQA")
    output.mkdir(parents=True, exist_ok=True)
    if args.verify_ready:
        if args.run_debug:
            parser.error("Choose --verify-ready or --run-debug")
        verify_ready(config, output)
        return
    validation = output / "input_validation.json"
    if validation.exists():
        old = json.loads(validation.read_text())
        if old["config_sha256"] != object_hash(config):
            raise ValueError("Existing preflight configuration differs")
        for role, path in [
            ("train", config["train_manifest"]),
            ("dev", config["dev_manifest"]),
            ("final", str(Path(config["train_manifest"]).with_name("final.jsonl"))),
        ]:
            if file_hash(path) != old["manifest_file_sha256"][role]:
                raise ValueError("Preflight manifest changed")
        # Recheck actual image hashes even when encoded-input profiles are reused.
        audit_manifests(
            train=read_manifest(config["train_manifest"], role="train"),
            dev=read_manifest(config["dev_manifest"], role="dev"),
        )
    else:
        validate_inputs(config, output)
    if args.run_debug:
        run_debug(config, output, args.updates, args.lstm_updates)
        gpu = json.loads((output / "gpu_preflight.json").read_text())
        atomic_json(
            output / "readiness.json",
            {
                "status": "ready",
                "config": config,
                "config_sha256": object_hash(config),
                "source_sha256": gpu["source_sha256"],
                "main_pilot_started": False,
                "data_validation_sha256": file_hash(validation),
                "gpu_preflight_sha256": file_hash(output / "gpu_preflight.json"),
            },
        )
        verify_ready(config, output)


if __name__ == "__main__":
    main()
