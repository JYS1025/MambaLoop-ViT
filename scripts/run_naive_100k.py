#!/usr/bin/env python3
"""Fail-closed preparation, smoke/resume and training queue for Naive GQA 100K."""

import argparse
import importlib.util
import json
import os
import re
import signal
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from run_gqa_overnight import ROOT, Stage, Supervisor, digest, now, read_json, save_json


def guard_reference_environment():
    for package in ["fla", "causal_conv1d"]:
        if importlib.util.find_spec(package) is not None:
            raise RuntimeError(f"Unvalidated optional kernel is visible: {package}")


def data_ready():
    path = ROOT / "artifacts/datasets/gqa_100k/provenance.json"
    if not path.exists():
        return False
    info = read_json(path)
    selection = ROOT / "artifacts/gqa_100k/selection.json"
    return (
        info.get("selected_split_sizes") == {"train": 100000, "dev": 1000, "final": 2000}
        and info.get("completed_at") is not None
        and selection.exists()
        and read_json(selection).get("plan_only") is False
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/gqa_naive_100k.json")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/runs/gqa_naive_100k_seed42")
    parser.add_argument(
        "--validation", type=Path, default=ROOT / "artifacts/naive_100k_optimization/validation.json"
    )
    parser.add_argument(
        "--resume-evidence",
        type=Path,
        default=ROOT / "artifacts/naive_100k_optimization/resume_check/result.json",
    )
    parser.add_argument("--data-pid", type=int)
    parser.add_argument("--fetch-data", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.fetch_data and args.data_pid:
        parser.error("Choose managed --fetch-data or an external --data-pid")
    output = args.output.resolve()
    status_path = output / "control/status.json"
    if args.status:
        print(json.dumps(read_json(status_path), indent=2))
        return
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError("Use a fresh run directory or explicit --resume")
    validation = read_json(args.validation)
    if validation["status"] != "complete" or not validation["cases"][validation["selected"]]["accepted"]:
        raise ValueError("A passed numerical validation is required")
    resume_evidence = read_json(args.resume_evidence)
    if (
        resume_evidence["status"] != "passed"
        or resume_evidence["execution"] != validation["selected_execution"]
    ):
        raise ValueError("Actual-model resume verification is required")
    for path, expected in validation["source_sha256"].items():
        if digest(path) != expected:
            raise ValueError(f"Code changed since numerical validation: {path}")
    config = read_json(args.config)
    if any(config.get(k) != value for k, value in validation["selected_execution"].items()):
        raise ValueError("Configuration does not use the numerically validated execution policy")
    if config["epochs"] != 1 or config["gradient_accumulation"] != 8:
        raise ValueError("The locked budget is 100K examples, one epoch, effective batch eight")
    guard_reference_environment()
    supervisor = Supervisor(output, poll=30, stage_hours=30, max_hours=40)
    protocol_path = supervisor.control / "protocol.json"
    if args.resume:
        protocol = read_json(protocol_path)
        old = read_json(status_path)
        if old["status"] == "complete":
            print(json.dumps(old, indent=2))
            return
        supervisor.state["completed_stages"] = old["completed_stages"]
        supervisor.max_seconds = (
            datetime.fromisoformat(protocol["deadline"]) - datetime.now(UTC)
        ).total_seconds()
        supervisor.bound = protocol["bound_files"]
    else:
        files = [
            *sorted((ROOT / "src/looped_vision").glob("*.py")),
            args.config.resolve(),
            args.validation.resolve(),
            args.resume_evidence.resolve(),
            ROOT / "requirements.lock.txt",
            ROOT / "upstream.lock.json",
            ROOT / "scripts/run_naive_100k.py",
            ROOT / "scripts/run_gqa_overnight.py",
            ROOT / "scripts/preflight_gqa.py",
            ROOT / "scripts/validate_naive_execution.py",
            ROOT / "scripts/check_naive_resume.py",
            ROOT / "scripts/fetch_gqa.py",
        ]
        supervisor.bound = {str(path): digest(path) for path in files}
        protocol = {
            "method": "P1 naive looping, shared blocks [12,16), K=3, vision LoRA r8/alpha16",
            "training_examples": 100000,
            "epochs": 1,
            "effective_batch": 8,
            "microbatch": 1,
            "optimizer_updates": 12500,
            "initialization": "Fresh original pretrained model and seed42 LoRA",
            "precision": {
                "vision": "FP32",
                "decoder_storage": "NF4",
                "decoder_compute": "BF16",
                "tf32": False,
            },
            "execution": validation["selected_execution"],
            "dev_accuracy_samples_seen": config["dev_accuracy_samples_seen"],
            "final_policy": "Existing pilot GQA test-dev 2K reused descriptively; no final-based tuning or checkpoint selection",
            "failure_policy": "Stop; no precision, learning-rate, batch or kernel changes; no blind retries",
            "managed_preparation": args.fetch_data,
            "stage_hours": 30,
            "max_hours": 40,
            "deadline": (datetime.now(UTC) + timedelta(hours=40)).isoformat(),
            "bound_files": supervisor.bound,
        }
        save_json(protocol_path, protocol)
    original_guard = supervisor.guard

    def guard():
        guard_reference_environment()
        original_guard()

    supervisor.guard = guard
    supervisor.state.update(protocol=str(protocol_path), policy={"stage_hours": 30, "max_hours": 40})

    def stop(_signum, _frame):
        raise KeyboardInterrupt("Stop requested")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    python = ROOT / ".venv/bin/python"
    preflight = output / "preflight"
    train_output = output / "P1"
    try:
        if (args.fetch_data or protocol.get("managed_preparation", False)) and not data_ready():
            supervisor.stage_seconds = 3 * 3600
            supervisor.execute(
                Stage(
                    "prepare_data",
                    [
                        python,
                        ROOT / "scripts/fetch_gqa.py",
                        "--output",
                        ROOT / "artifacts/datasets/gqa_100k",
                        "--manifests",
                        ROOT / "artifacts/gqa_100k",
                        "--train-size",
                        "100000",
                        "--dev-size",
                        "1000",
                        "--test-size",
                        "2000",
                        "--seed",
                        "42",
                        "--workers",
                        "8",
                        "--mirror",
                    ],
                    [
                        ROOT / "artifacts/datasets/gqa_100k/provenance.json",
                        ROOT / "artifacts/gqa_100k/selection.json",
                        ROOT / "artifacts/gqa_100k/split_audit.json",
                    ],
                )
            )
            supervisor.stage_seconds = 30 * 3600
        supervisor.state.update(status="waiting_for_data", stage="data_preparation", data_pid=args.data_pid)
        supervisor.persist()
        began = time.monotonic()
        while not data_ready():
            supervisor.guard()
            if time.monotonic() - began > 3 * 3600:
                raise TimeoutError("Dataset preparation exceeded three hours")
            if args.data_pid and not Path(f"/proc/{args.data_pid}").exists():
                raise RuntimeError("Dataset process exited before successful verified preparation")
            data_log = ROOT / "artifacts/naive_100k_optimization/data_preparation.log"
            if data_log.exists():
                with data_log.open("rb") as stream:
                    stream.seek(max(0, data_log.stat().st_size - 8192))
                    matches = re.findall(rb"Images verified (\d+) / (\d+)", stream.read())
                if matches:
                    verified, total = matches[-1]
                    supervisor.state["data_progress"] = {
                        "verified_images": int(verified),
                        "total_images": int(total),
                        "log": str(data_log),
                    }
            supervisor.persist()
            time.sleep(15)
        provenance = read_json(ROOT / "artifacts/datasets/gqa_100k/provenance.json")
        for role in ["train", "dev", "final"]:
            manifest = ROOT / f"artifacts/gqa_100k/{role}.jsonl"
            if digest(manifest) != provenance["manifests_sha256"][role]:
                raise ValueError(f"Prepared {role} manifest differs from download provenance")
        for path in [
            *sorted((ROOT / "artifacts/gqa_100k").glob("*.jsonl")),
            ROOT / "artifacts/gqa_100k/selection.json",
            ROOT / "artifacts/gqa_100k/split_audit.json",
            ROOT / "artifacts/datasets/gqa_100k/provenance.json",
        ]:
            supervisor.bound[str(path)] = digest(path)
        protocol["bound_files"] = supervisor.bound
        save_json(protocol_path, protocol)
        supervisor.execute(
            Stage(
                "input_validation",
                [python, ROOT / "scripts/preflight_gqa.py", "--config", args.config, "--output", preflight],
                [preflight / "input_validation.json", preflight / "train_input_profiles.json"],
            )
        )
        audited = read_json(preflight / "input_validation.json")
        if (
            audited["splits"]["train"]["questions"] != 100000
            or audited["splits"]["dev"]["questions"] != 1000
            or audited["final"]["questions"] != 2000
        ):
            raise ValueError("Preflight did not validate the exact 100K/1K/2K split sizes")
        supervisor.acquire(ROOT / "artifacts/locks/qwen35_gpu0.lock")
        new_shape_report = supervisor.control / "new_shape_validation.json"
        command = [
            python,
            ROOT / "scripts/validate_naive_execution.py",
            "--config",
            args.config,
            "--profiles",
            preflight / "train_input_profiles.json",
            "--steps",
            "4",
            "--output",
            new_shape_report,
            "--lock-fd",
            str(supervisor.lock.fileno()),
        ]
        if not config["cache_frozen_nf4_backward"]:
            command.append("--skip-cache-candidate")
        supervisor.execute(Stage("new_shape_validation", command, [new_shape_report]))
        if not read_json(new_shape_report)["cases"][validation["selected"]]["accepted"]:
            raise ValueError("The fixed execution policy failed the new 100K stress inputs")
        checkpoint = train_output / "checkpoints/latest.pt"
        common = [
            python,
            "-m",
            "looped_vision.train_vqa",
            "train",
            "--config",
            args.config,
            "--case",
            "P1",
            "--output",
            train_output,
        ]
        smoke_record = supervisor.state["completed_stages"].get("smoke_1024_examples", {})
        smoke_done = len(smoke_record.get("artifact_sha256", {})) == 2
        smoke_command = [*common, "--stop-after-updates", "128"]
        if checkpoint.exists() and args.resume and not smoke_done:
            smoke_command += ["--resume", checkpoint]
        supervisor.execute(
            Stage("smoke_1024_examples", smoke_command, [], str(train_output / "training.jsonl"))
        )
        if not smoke_done:
            summary = read_json(train_output / "summary.json")
            if summary["state"]["step"] != 128 or summary["state"]["samples_seen"] != 1024:
                raise ValueError("Smoke run did not stop at the prescribed optimizer/sample cursor")
            if summary["memory"]["peak_reserved_gib"] > 16:
                raise MemoryError("Smoke run exceeded the fixed 16GiB reserved-memory budget")
            frozen_summary = supervisor.control / "smoke_summary.json"
            save_json(frozen_summary, summary)
            frozen_checkpoint = train_output / "checkpoints/smoke_000128.pt"
            if frozen_checkpoint.exists():
                if digest(frozen_checkpoint) != digest(checkpoint):
                    raise ValueError("An existing immutable smoke checkpoint differs")
            else:
                os.link(checkpoint, frozen_checkpoint)
            supervisor.state["completed_stages"]["smoke_1024_examples"]["artifact_sha256"] = {
                str(p): digest(p) for p in [frozen_summary, frozen_checkpoint]
            }
            supervisor.persist()
        supervisor.execute(
            Stage(
                "train_100k",
                [*common, "--resume", checkpoint],
                [train_output / "summary.json", train_output / "checkpoints/best.pt"],
                str(train_output / "training.jsonl"),
            )
        )
        state = read_json(train_output / "summary.json")["state"]
        if state["status"] != "complete" or state["step"] != 12500 or state["samples_seen"] != 100000:
            raise ValueError("Training did not complete the locked 100K budget")
        supervisor.execute(
            Stage(
                "final_evaluation",
                [
                    python,
                    "-m",
                    "looped_vision.train_vqa",
                    "evaluate",
                    "--checkpoint",
                    train_output / "checkpoints/best.pt",
                    "--manifest",
                    ROOT / "artifacts/gqa_100k/final.jsonl",
                    "--role",
                    "final",
                    "--output",
                    output / "final.json",
                ],
                [output / "final.json"],
            )
        )
        supervisor.state.update(status="complete", stage=None, finished_at=now())
        supervisor.persist()
    except BaseException as error:
        supervisor.terminate_child()
        supervisor.state.update(
            status="stopped" if isinstance(error, KeyboardInterrupt) else "failed",
            error=repr(error),
            finished_at=now(),
        )
        supervisor.persist()
        raise
    finally:
        if supervisor.lock:
            supervisor.lock.close()


if __name__ == "__main__":
    main()
