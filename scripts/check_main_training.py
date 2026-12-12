#!/usr/bin/env python3
"""Exercise the real 2B training CLI on tiny, explicitly synthetic fixtures."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from looped_vision.model_runtime import ROOT, parameter_hash
from looped_vision.trainer import atomic_json, read_checkpoint


def fixtures(directory):
    for split, source, count, offset in [
        ("train", "train", 5, 0),
        ("dev", "val", 2, 20),
        ("final", "testdev", 2, 40),
    ]:
        rows = []
        for index in range(count):
            color = ["red", "blue"][index % 2]
            image = Image.new("RGB", (128, 128), "white")
            ImageDraw.Draw(image).rectangle((25, 25, 100, 100), fill=color)
            image.putpixel((0, 0), (offset + index, 120, 10))
            name = f"{split}_{index}.png"
            image.save(directory / name)
            rows.append(
                {
                    "id": f"{split}-{index}",
                    "image_id": f"{split}-image-{index}",
                    "image": name,
                    "question": "What color is the square?",
                    "answer": color,
                    "source_split": source,
                    "dataset": "synthetic_debug",
                    "types": {"semantic": "attr", "structural": "query"},
                }
            )
        (directory / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    config = {
        "dataset_kind": "synthetic_debug",
        "train_manifest": str(directory / "train.jsonl"),
        "dev_manifest": str(directory / "dev.jsonl"),
        "epochs": 2,
        "gradient_accumulation": 2,
        "image_resolution": 128,
        "num_workers": 0,
        "save_interval": 2,
        "eval_interval": 2,
        "eval_loss_samples": 1,
    }
    atomic_json(directory / "config.json", config)


def same_tree(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_tree(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same_tree(x, y) for x, y in zip(a, b))
    return a == b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", required=True, help="A fresh artifact directory; approximately 1–5 minutes"
    )
    args = parser.parse_args()
    directory = Path(args.output).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    fixtures(directory)

    def run(label, *arguments):
        command = [sys.executable, "-m", "looped_vision.train_vqa", *map(str, arguments)]
        print(label, flush=True)
        atomic_json(directory / f"{label}.command.json", command)
        with (directory / f"{label}.log").open("w") as log:
            subprocess.run(command, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)

    common = ["--config", directory / "config.json"]
    resumed = directory / "P4_resumed"
    run("P4_stop", "train", *common, "--case", "P4", "--output", resumed, "--stop-after-updates", 2)
    run(
        "P4_resume",
        "train",
        *common,
        "--case",
        "P4",
        "--output",
        resumed,
        "--resume",
        resumed / "checkpoints/latest.pt",
    )
    summaries, identities = {}, []
    expected_counts = {"P0": 196608, "P1": 196608, "P2": 196608, "P3": 196609, "P4": 591233}
    for case, expected in expected_counts.items():
        output = directory / case
        run(case, "train", *common, "--case", case, "--output", output)
        summary = json.loads((output / "summary.json").read_text())
        saved = read_checkpoint(output / "checkpoints/latest.pt")
        identity = saved["identity"]
        assert summary["state"]["step"] == 6 and summary["state"]["status"] == "complete"
        assert summary["trainable_parameters"] == expected
        assert parameter_hash(saved["parameters"]) != identity["model"]["initial_trainable_sha256"]
        if case in {"P3", "P4"}:
            gates = {
                n.removeprefix("gate."): p for n, p in saved["parameters"].items() if n.startswith("gate.")
            }
            assert parameter_hash(gates) != identity["model"]["initial_gate_sha256"]
        identities.append(identity["model"])
        summaries[case] = summary
    assert len({m["initial_lora_sha256"] for m in identities}) == 1
    full = read_checkpoint(directory / "P4/checkpoints/latest.pt")
    partial = read_checkpoint(resumed / "checkpoints/latest.pt")
    fields = ["identity", "parameters", "optimizer", "scheduler", "state", "rng"]
    resume_checks = {key: same_tree(full[key], partial[key]) for key in fields}
    assert all(resume_checks.values()), resume_checks
    histories = [
        [json.loads(line) for line in (p / "training.jsonl").read_text().splitlines()]
        for p in [directory / "P4", resumed]
    ]
    for a, b in zip(*histories):
        for key in ["sample_ids", "answer_nll", "gradient_norm_before_clip", "learning_rates"]:
            assert a[key] == b[key], (key, a[key], b[key])

    # One real spawn-worker loader run verifies worker serialization and CPU
    # preprocessing after CUDA was initialized in the parent training process.
    config = json.loads((directory / "config.json").read_text())
    config.update(num_workers=2, epochs=1, gradient_accumulation=8, eval_interval=0)
    atomic_json(directory / "workers.json", config)
    run(
        "spawn_workers",
        "train",
        "--config",
        directory / "workers.json",
        "--case",
        "P0",
        "--output",
        directory / "workers",
    )
    for case in ["P0", "P4"]:
        run(
            f"evaluate_{case}",
            "evaluate",
            "--checkpoint",
            directory / case / "checkpoints/best.pt",
            "--manifest",
            directory / "final.jsonl",
            "--role",
            "final",
            "--output",
            directory / f"{case}_final.json",
        )
    run(
        "frozen_reference",
        "evaluate",
        *common,
        "--case",
        "F0",
        "--manifest",
        directory / "final.jsonl",
        "--role",
        "final",
        "--output",
        directory / "F0_final.json",
    )
    run(
        "compare",
        "compare",
        "--dataset-kind",
        "synthetic_debug",
        "--manifest",
        directory / "final.jsonl",
        "--a",
        directory / "P4_final.json",
        "--b",
        directory / "P0_final.json",
        "--output",
        directory / "paired.json",
    )
    run(
        "analyze",
        "analyze",
        "--checkpoint",
        directory / "P4/checkpoints/best.pt",
        "--manifest",
        directory / "dev.jsonl",
        "--limit",
        2,
        "--output",
        directory / "gates",
    )
    assert len(list((directory / "gates").glob("*.png"))) == 4
    report = {
        "scope": "Synthetic CLI integration only; no GQA accuracy or method improvement claim",
        "resume_bitwise_equal": resume_checks,
        "training_order_loss_gradient_lr_equal": True,
        "initial_lora_identical_across_all_five_cases": True,
        "all_five_adapters_updated": True,
        "scalar_and_lstm_gates_updated": True,
        "spawn_workers": json.loads((directory / "workers/summary.json").read_text())["state"],
        "summaries": summaries,
        "source_sha256": full["identity"]["model"]["source_sha256"],
    }
    atomic_json(directory / "verification.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
