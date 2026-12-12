#!/usr/bin/env python3
"""Queue the matched K1 control after successful Naive training and evaluation."""

import argparse
import fcntl
import importlib.util
import json
import os
import signal
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from run_gqa_overnight import ROOT, Stage, Supervisor, digest, now, read_json, save_json


def dependency_ready(state):
    if state.get("status") in {"failed", "stopped"}:
        raise RuntimeError("Naive predecessor failed/stopped; the K1 control will not start")
    if state.get("status") != "complete":
        return False
    if not {"train_100k", "final_evaluation"} <= state.get("completed_stages", {}).keys():
        raise ValueError("Predecessor claims completion without training and final evaluation")
    return True


def verify_config_matches(control, predecessor):
    if control != predecessor:
        raise ValueError("K1 configuration must exactly match Naive; the CLI case alone changes K")
    if control["epochs"] != 1 or control["gradient_accumulation"] != 8 or control["seed"] != 42:
        raise ValueError("The control requires one 100K epoch, effective batch eight and seed42")
    if control["parallel_examples"] != 2 or control["delta_backend"] != "reference":
        raise ValueError("The control must validate the same two-stream reference execution policy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/gqa_k1_100k.json")
    parser.add_argument("--workspace", type=Path, default=ROOT / "artifacts/workspaces/gqa_k1_100k_seed42")
    parser.add_argument("--predecessor", type=Path, default=ROOT / "artifacts/runs/gqa_naive_100k_seed42")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/runs/gqa_k1_100k_seed42")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    args.workspace, args.predecessor, args.output = [
        p.resolve() for p in [args.workspace, args.predecessor, args.output]
    ]
    status_path = args.output / "control/status.json"
    if args.status:
        print(json.dumps(read_json(status_path), indent=2))
        return
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError("Existing K1 queue/run; inspect --status or explicitly --resume")
    config = read_json(args.config)
    verify_config_matches(config, read_json(ROOT / "configs/gqa_naive_100k.json"))
    expected_module = args.workspace / "src/looped_vision/__init__.py"
    spec = importlib.util.find_spec("looped_vision")
    if not spec or Path(spec.origin).resolve() != expected_module:
        raise ValueError("Launch with PYTHONPATH pointing to the isolated K1 workspace src")
    queue_lock_path = ROOT / "artifacts/locks/gqa_k1_100k_seed42.queue.lock"
    queue_lock_path.parent.mkdir(parents=True, exist_ok=True)
    queue_lock = queue_lock_path.open("a+")
    fcntl.flock(queue_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    supervisor = Supervisor(args.output, poll=30, stage_hours=30, max_hours=40)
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
            *sorted((args.workspace / "src/looped_vision").glob("*.py")),
            *sorted((args.workspace / "scripts").glob("*.py")),
            args.workspace / "upstream.lock.json",
            args.workspace / "requirements.lock.txt",
            args.workspace / "source_origin.json",
            args.workspace / "source_snapshot.tar.gz",
            args.config.resolve(),
            ROOT / "configs/gqa_naive_100k.json",
            ROOT / "scripts/run_k1_100k.py",
            ROOT / "scripts/run_gqa_overnight.py",
            args.predecessor / "control/protocol.json",
            args.predecessor / "P1/experiment.json",
            args.predecessor / "preflight/input_validation.json",
            args.predecessor / "preflight/train_input_profiles.json",
            args.predecessor / "preflight/dev_input_profiles.json",
            *sorted((ROOT / "artifacts/gqa_100k").glob("*.jsonl")),
        ]
        supervisor.bound = {str(p): digest(p) for p in files}
        protocol = {
            "case": "P0",
            "method": "Original vision encoder K=1 + same vision LoRA on blocks [12,16)",
            "predecessor": str(args.predecessor),
            "workspace": str(args.workspace),
            "source_archive": str(args.workspace / "source_snapshot.tar.gz"),
            "source_archive_sha256": digest(args.workspace / "source_snapshot.tar.gz"),
            "training_examples": 100000,
            "epochs": 1,
            "optimizer_updates": 12500,
            "microbatch": 1,
            "effective_batch": 8,
            "trainable_parameters": 196608,
            "initialization": "Fresh original pretrained base and seed42 LoRA; no Naive trained adapters reused",
            "matching_policy": "Same data/order/LoRA scope/initialization/optimizer/LR/precision/execution/dev selection; K differs",
            "precision": {
                "vision": "FP32",
                "decoder_storage": "NF4",
                "decoder_compute": "BF16",
                "tf32": False,
            },
            "validation_before_training": [
                "Same input bytes/config",
                "16 exact optimizer updates and dev decoding",
                "Same adapter initialization",
                "Actual checkpoint/resume equivalence",
            ],
            "dev_accuracy_samples_seen": config["dev_accuracy_samples_seen"],
            "final_policy": "Same pilot GQA test-dev 2K, descriptive reuse; choose checkpoints by dev only",
            "failure_policy": "Stop on failed predecessor, validation, source/data mismatch, OOM/nonfinite values or child failure; no blind retries/settings changes",
            "deadline": (datetime.now(UTC) + timedelta(hours=40)).isoformat(),
            "max_hours_including_wait": 40,
            "training_stage_hours": 30,
            "bound_files": supervisor.bound,
        }
        save_json(protocol_path, protocol)
    base_guard = supervisor.guard

    def guard():
        for package in ["fla", "causal_conv1d"]:
            if importlib.util.find_spec(package) is not None:
                raise RuntimeError(f"Unvalidated optional kernel became visible: {package}")
        base_guard()

    supervisor.guard = guard
    supervisor.state.update(
        protocol=str(protocol_path), case="P0", loops=1, predecessor=str(args.predecessor)
    )

    def stop(_number, _frame):
        raise KeyboardInterrupt("Stop requested")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    python = ROOT / ".venv/bin/python"
    tools = args.workspace / "scripts"
    preflight = args.output / "preflight"
    train_output = args.output / "P0"
    audit = [python, tools / "audit_k1_control.py"]
    audit_common = ["--config", args.config, "--predecessor", args.predecessor]
    try:
        supervisor.state.update(status="queued", stage="wait_naive_completion", gpu_lock_held=False)
        supervisor.persist()
        print(f"{now()} QUEUED K1 after {args.predecessor}", flush=True)
        while True:
            supervisor.guard()
            predecessor = read_json(args.predecessor / "control/status.json")
            supervisor.state["predecessor_progress"] = {
                k: predecessor.get(k) for k in ["status", "stage", "progress", "heartbeat_at"]
            }
            if dependency_ready(predecessor):
                break
            pid = predecessor.get("pid")
            if not pid or not Path(f"/proc/{pid}").exists():
                raise RuntimeError("Naive supervisor exited without successful completion")
            supervisor.persist()
            time.sleep(30)
        predecessor_summary = read_json(args.predecessor / "P1/summary.json")
        previous = predecessor_summary["state"]
        if (
            previous["status"] != "complete"
            or previous["step"] != 12500
            or previous["samples_seen"] != 100000
        ):
            raise ValueError("The predecessor did not complete the same 100K/12,500-update budget")
        for stage in predecessor["completed_stages"].values():
            for path, expected in stage["artifact_sha256"].items():
                if digest(path) != expected:
                    raise RuntimeError(f"Completed Naive artifact changed: {path}")
        for path in [
            args.predecessor / "P1/summary.json",
            args.predecessor / "P1/checkpoints/best.pt",
            args.predecessor / "P1/training.jsonl",
            args.predecessor / "final.json",
        ]:
            supervisor.bound[str(path)] = digest(path)
        protocol["bound_files"] = supervisor.bound
        save_json(protocol_path, protocol)
        began = time.monotonic()
        while supervisor.lock is None:
            supervisor.guard()
            try:
                supervisor.acquire(ROOT / "artifacts/locks/qwen35_gpu0.lock")
            except RuntimeError:
                if time.monotonic() - began > 300:
                    raise TimeoutError("GPU lock did not become available after Naive completed") from None
                time.sleep(1)
        supervisor.state["gpu_lock_held"] = True
        supervisor.execute(
            Stage(
                "matched_inputs",
                [*audit, "inputs", *audit_common, "--output", preflight / "matched_inputs.json"],
                [preflight / "matched_inputs.json", preflight / "train_input_profiles.json"],
            )
        )
        validation = supervisor.control / "execution_validation.json"
        supervisor.stage_seconds = 3600
        supervisor.execute(
            Stage(
                "k1_numerical_validation",
                [
                    python,
                    tools / "validate_k1_execution.py",
                    "--case",
                    "P0",
                    "--config",
                    args.config,
                    "--profiles",
                    preflight / "train_input_profiles.json",
                    "--checkpoint",
                    ROOT / "artifacts/runs/gqa_pilot_seed42/P0/checkpoints/best.pt",
                    "--steps",
                    "16",
                    "--skip-cache-candidate",
                    "--output",
                    validation,
                    "--lock-fd",
                    str(supervisor.lock.fileno()),
                ],
                [validation],
            )
        )
        supervisor.execute(
            Stage(
                "matched_initialization",
                [
                    *audit,
                    "initialization",
                    *audit_common,
                    "--validation",
                    validation,
                    "--output",
                    supervisor.control / "matched_initialization.json",
                ],
                [supervisor.control / "matched_initialization.json"],
            )
        )
        resume = supervisor.control / "resume_check"
        supervisor.execute(
            Stage(
                "k1_resume_validation",
                [
                    python,
                    tools / "check_k1_resume.py",
                    "--case",
                    "P0",
                    "--config",
                    args.config,
                    "--validation",
                    validation,
                    "--output",
                    resume,
                    "--lock-fd",
                    str(supervisor.lock.fileno()),
                ],
                [resume / "result.json"],
            )
        )
        if read_json(resume / "result.json").get("case") != "P0":
            raise ValueError("Resume proof does not belong to K1/P0")
        supervisor.stage_seconds = 30 * 3600
        common = [
            python,
            "-m",
            "looped_vision.train_vqa",
            "train",
            "--config",
            args.config,
            "--case",
            "P0",
            "--output",
            train_output,
        ]
        checkpoint = train_output / "checkpoints/latest.pt"
        smoke_record = supervisor.state["completed_stages"].get("smoke_1024_examples", {})
        smoke_done = len(smoke_record.get("artifact_sha256", {})) == 2
        command = [*common, "--stop-after-updates", "128"]
        if args.resume and checkpoint.exists() and not smoke_done:
            command += ["--resume", checkpoint]
        supervisor.execute(Stage("smoke_1024_examples", command, [], str(train_output / "training.jsonl")))
        if not smoke_done:
            summary = read_json(train_output / "summary.json")
            if summary["state"]["step"] != 128 or summary["state"]["samples_seen"] != 1024:
                raise ValueError("K1 smoke cursor differs from the fixed budget")
            if summary["trainable_parameters"] != 196608 or summary["memory"]["peak_reserved_gib"] > 16:
                raise ValueError("K1 smoke violated parameter/memory limits")
            saved_summary = supervisor.control / "smoke_summary.json"
            save_json(saved_summary, summary)
            saved_checkpoint = train_output / "checkpoints/smoke_000128.pt"
            if saved_checkpoint.exists():
                if digest(saved_checkpoint) != digest(checkpoint):
                    raise ValueError("Immutable smoke checkpoint changed")
            else:
                os.link(checkpoint, saved_checkpoint)
            supervisor.state["completed_stages"]["smoke_1024_examples"]["artifact_sha256"] = {
                str(p): digest(p) for p in [saved_summary, saved_checkpoint]
            }
            supervisor.persist()
        supervisor.execute(
            Stage(
                "train_k1_100k",
                [*common, "--resume", checkpoint],
                [train_output / "summary.json", train_output / "checkpoints/best.pt"],
                str(train_output / "training.jsonl"),
            )
        )
        summary = read_json(train_output / "summary.json")
        if (
            summary["state"]["status"] != "complete"
            or summary["state"]["samples_seen"] != 100000
            or summary["state"]["step"] != 12500
        ):
            raise ValueError("K1 did not complete the prescribed 100K budget")
        supervisor.execute(
            Stage(
                "matched_budget",
                [
                    *audit,
                    "completed",
                    *audit_common,
                    "--run",
                    args.output,
                    "--output",
                    supervisor.control / "matched_budget.json",
                ],
                [supervisor.control / "matched_budget.json"],
            )
        )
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
                    args.output / "final.json",
                ],
                [args.output / "final.json"],
            )
        )
        supervisor.execute(
            Stage(
                "compare_naive_k1",
                [
                    python,
                    "-m",
                    "looped_vision.train_vqa",
                    "compare",
                    "--manifest",
                    ROOT / "artifacts/gqa_100k/final.jsonl",
                    "--a",
                    args.predecessor / "final.json",
                    "--b",
                    args.output / "final.json",
                    "--output",
                    args.output / "naive_vs_k1.json",
                ],
                [args.output / "naive_vs_k1.json"],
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
        queue_lock.close()


if __name__ == "__main__":
    main()
