#!/usr/bin/env python3
"""Audit matched initialization/data/budget for the queued K1 control."""

import argparse
import itertools
import json
import shutil
from pathlib import Path

from looped_vision.gqa_data import audit_manifests, file_hash, object_hash, read_manifest
from looped_vision.model_runtime import ROOT, environment, load_config
from looped_vision.trainer import atomic_json, read_checkpoint


def assert_matched_models(left, right):
    for key in [
        "model_repo",
        "model_revision",
        "model_provenance_sha256",
        "initial_lora_sha256",
        "initial_trainable_sha256",
        "lora_targets",
        "trainable_parameters",
        "precision",
        "execution",
        "versions",
        "transformers_commit",
    ]:
        if left[key] != right[key]:
            raise ValueError(f"Matched control differs in {key}")
    if left["trainable_parameters"] != 196608:
        raise ValueError("The matched control requires exactly 196,608 trainable LoRA parameters")
    lhs, rhs = left["source_sha256"], right["source_sha256"]
    if lhs.keys() != rhs.keys() or any(lhs[k] != rhs[k] for k in lhs if k != "model_runtime.py"):
        raise ValueError("Source changes beyond the isolated P0 runtime permission")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["inputs", "initialization", "completed"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--predecessor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    predecessor = json.loads((args.predecessor / "P1/experiment.json").read_text())
    config = load_config(args.config)
    if config != predecessor["config"]:
        raise ValueError("K1 must use the identical resolved configuration as Naive K3")
    if args.command == "inputs":
        old = json.loads((args.predecessor / "preflight/input_validation.json").read_text())
        if old["config_sha256"] != object_hash(config):
            raise ValueError("Preprocessing configuration differs from the verified Naive inputs")
        for name in ["data.py", "gqa_data.py"]:
            if file_hash(ROOT / "src/looped_vision" / name) != predecessor["model"]["source_sha256"][name]:
                raise ValueError("The input preprocessing implementation differs")
        paths = {
            "train": Path(config["train_manifest"]),
            "dev": Path(config["dev_manifest"]),
            "final": Path(config["train_manifest"]).with_name("final.jsonl"),
        }
        for role, path in paths.items():
            if file_hash(path) != old["manifest_file_sha256"][role]:
                raise ValueError(f"The {role} manifest differs from Naive")
        records = {role: read_manifest(path, role=role) for role, path in paths.items()}
        actual = audit_manifests(**records)
        for role, size in [("train", 100000), ("dev", 1000), ("final", 2000)]:
            expected = old["final"] if role == "final" else old["splits"][role]
            if actual[role]["questions"] != size or actual[role]["fingerprint"] != expected["fingerprint"]:
                raise ValueError(f"Actual {role} image bytes or identities differ")
        current = environment()
        for key in ["versions", "transformers_commit"]:
            if current[key] != predecessor["model"][key]:
                raise ValueError(f"The software environment differs in {key}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        for role in ["train", "dev"]:
            source = args.predecessor / f"preflight/{role}_input_profiles.json"
            target = args.output.parent / source.name
            if not target.exists():
                shutil.copy2(source, target)
            if file_hash(source) != file_hash(target):
                raise ValueError("Copied shape profiles differ")
        result = {
            "status": "passed",
            "scope": "Same raw image bytes, QA IDs, split fingerprints, processor configuration and preprocessing source",
            "sizes": {k: len(v) for k, v in records.items()},
            "config_sha256": object_hash(config),
        }
    elif args.command == "initialization":
        report = json.loads(args.validation.read_text())
        if (
            report.get("case") != "P0"
            or report["status"] != "complete"
            or not report["cases"]["parallel_two"]["accepted"]
        ):
            raise ValueError("The K1 exact numerical/decoding/memory gate did not pass")
        if any(config[key] != value for key, value in report["selected_execution"].items()):
            raise ValueError("The proposed main run differs from the validated execution policy")
        tested_metadata = {
            **report["model_metadata"],
            "execution": {**report["model_metadata"]["execution"], **report["selected_execution"]},
        }
        assert_matched_models(predecessor["model"], tested_metadata)
        for path, expected in report["source_sha256"].items():
            if file_hash(path) != expected:
                raise ValueError("Isolated source changed after numerical validation")
        result = {
            "status": "passed",
            "same_initial_lora": True,
            "trainable_parameters": 196608,
            "scope": "Same fresh pretrained backbone, adapter initialization/scope, precision and execution policy",
        }
    else:
        control = json.loads((args.run / "P0/experiment.json").read_text())
        if control["case"] != "P0" or control["config"] != predecessor["config"]:
            raise ValueError("The completed run is not the matched P0 control")
        assert_matched_models(predecessor["model"], control["model"])
        if control["splits"] != predecessor["splits"]:
            raise ValueError("Training/dev split identities differ")
        count = 0
        with (
            (args.predecessor / "P1/training.jsonl").open() as left,
            (args.run / "P0/training.jsonl").open() as right,
        ):
            for a, b in itertools.zip_longest(left, right):
                if a is None or b is None:
                    raise ValueError("Optimizer update counts differ")
                a, b = json.loads(a), json.loads(b)
                for key in ["step", "epoch", "source_epoch", "samples_seen", "sample_ids", "learning_rates"]:
                    if a[key] != b[key]:
                        raise ValueError(
                            f"The learning schedule/sample order differs at update {count + 1}: {key}"
                        )
                count += 1
        if count != 12500:
            raise ValueError("Both conditions must complete exactly 12,500 updates")
        selected_steps = {}
        for name, path in [
            ("naive", args.predecessor / "P1/checkpoints/best.pt"),
            ("k1", args.run / "P0/checkpoints/best.pt"),
        ]:
            selected_steps[name] = read_checkpoint(path)["state"]["step"]
        result = {
            "status": "passed",
            "updates": count,
            "examples": 100000,
            "identical_sample_order_and_learning_rates": True,
            "selected_checkpoint_steps": selected_steps,
            "selection_policy": "Same predeclared dev evaluations at 10K/30K/50K/100K",
        }
    atomic_json(args.output, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
