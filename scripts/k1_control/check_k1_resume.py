#!/usr/bin/env python3
"""K1 real-model continuous versus interrupted/resumed training equivalence."""

import argparse
import fcntl
import json
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

import torch

from looped_vision.gqa_data import read_manifest
from looped_vision.model_runtime import load_config
from looped_vision.trainer import atomic_json, read_checkpoint


def assert_equal(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for left, right in zip(a, b, strict=True):
            assert_equal(left, right)
    else:
        assert a == b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["P0"], default="P0")
    parser.add_argument("--config", required=True)
    parser.add_argument("--lock-fd", type=int)
    parser.add_argument(
        "--validation", type=Path, default=Path("artifacts/naive_100k_optimization/validation.json")
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts/naive_100k_optimization/resume_check"))
    args = parser.parse_args()
    report = json.loads(args.validation.read_text())
    if report["status"] != "complete" or not report["cases"][report["selected"]]["accepted"]:
        raise ValueError("Completed numerical validation is required")
    if args.output.exists():
        raise FileExistsError("Resume verification must use a fresh directory")
    args.output.mkdir(parents=True)
    if report.get("case") != args.case:
        raise ValueError("The numerical validation belongs to another experiment case")
    config = load_config(args.config)
    for role, limit in [("train", 32), ("dev", 8)]:
        records = read_manifest(config[role + "_manifest"], role=role)[:limit]
        path = args.output.resolve() / f"{role}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        config[role + "_manifest"] = str(path)
    config.update(
        **report["selected_execution"],
        epochs=2,
        eval_interval=0,
        save_interval=1,
        dev_accuracy_samples_seen=[16, 32, 48, 64],
    )
    config_path = args.output.resolve() / "config.json"
    atomic_json(config_path, config)
    lock_path = Path("artifacts/locks/qwen35_gpu0.lock")
    with lock_path.open("a+") if args.lock_fd is None else nullcontext(args.lock_fd) as lock:
        lock_fd = lock.fileno() if args.lock_fd is None else lock
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def launch(label, directory, *extra):
            command = [
                sys.executable,
                "-m",
                "looped_vision.train_vqa",
                "train",
                "--config",
                str(config_path),
                "--case",
                args.case,
                "--output",
                str(directory),
                *map(str, extra),
            ]
            atomic_json(args.output / f"{label}.command.json", command)
            with (args.output / f"{label}.log").open("w") as log:
                subprocess.run(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    pass_fds=(lock_fd,),
                    timeout=900,
                )

        full = args.output.resolve() / "continuous"
        resumed = args.output.resolve() / "resumed"
        launch("continuous", full)
        launch("interrupted", resumed, "--stop-after-updates", 3)
        launch("resumed", resumed, "--resume", resumed / "checkpoints/latest.pt")
        checkpoints = [read_checkpoint(p / "checkpoints/latest.pt") for p in [full, resumed]]
        for field in ["parameters", "optimizer", "scheduler", "rng", "state", "identity"]:
            assert_equal(checkpoints[0][field], checkpoints[1][field])
        logs = [
            [json.loads(line) for line in (p / "training.jsonl").read_text().splitlines()]
            for p in [full, resumed]
        ]
        assert len(logs[0]) == len(logs[1]) == 8
        for left, right in zip(*logs, strict=True):
            assert_equal(
                {k: v for k, v in left.items() if k != "seconds"},
                {k: v for k, v in right.items() if k != "seconds"},
            )
        result = {
            "case": args.case,
            "status": "passed",
            "updates": 8,
            "samples": 64,
            "interrupted_after_updates": 3,
            "identical": [
                "parameters",
                "optimizer",
                "scheduler",
                "rng",
                "state",
                "sample_order",
                "losses",
                "learning_rates",
            ],
            "execution": report["selected_execution"],
        }
        atomic_json(args.output / "result.json", result)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
