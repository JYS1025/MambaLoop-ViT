#!/usr/bin/env python3
"""Checkpoint-boundary handoff, exclusive GPU validation, and automatic recovery.

The old supervisor and its GPU lock remain active until a fresh complete P4
checkpoint is available. Every path after stopping it resumes the experiment;
failed optimization validation resumes the original implementation.
"""

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from performance_runtime import checked_plan, digest

from looped_vision.model_runtime import ROOT
from looped_vision.trainer import atomic_json, read_checkpoint


def now():
    return datetime.now(UTC).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text())


def log(**values):
    print(json.dumps({"time": now(), **values}), flush=True)


def verify_frozen_inputs(status, protocol):
    for name, expected in protocol["bound_files"].items():
        if digest(name) != expected:
            raise RuntimeError(f"Frozen input changed: {name}")
    for stage in status["completed_stages"].values():
        for name, expected in stage["artifact_sha256"].items():
            if digest(name) != expected:
                raise RuntimeError(f"Completed artifact changed: {name}")


def wait_gpu_lock(timeout=90):
    stream = (ROOT / "artifacts/locks/qwen35_gpu0.lock").open("a+")
    started = time.monotonic()
    while True:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(stream, fcntl.LOCK_UN)
            stream.close()
            return
        except BlockingIOError:
            if time.monotonic() - started > timeout:
                stream.close()
                raise TimeoutError("Previous GPU processes did not release their lock")
            time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "artifacts/runs/gqa_pilot_seed42")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--minimum-step", type=int, default=250)
    parser.add_argument("--probe-timeout", type=int, default=1800)
    args = parser.parse_args()
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    state_path = directory / "handoff.json"
    if state_path.exists():
        raise FileExistsError("Use a fresh handoff directory")
    control = args.run / "control"
    initial = read_json(control / "status.json")
    protocol = read_json(control / "protocol.json")
    if initial["status"] != "running" or initial["stage"] != "train_P4":
        raise RuntimeError("This handoff is restricted to the current P4 training stage")
    pid = initial["pid"]
    command = Path(f"/proc/{pid}/cmdline").read_bytes().decode().strip("\0").split("\0")
    if len(command) < 2 or Path(command[1]).resolve() != ROOT / "scripts/run_gqa_overnight.py":
        raise RuntimeError("Unexpected supervisor command; refusing to signal it")
    verify_frozen_inputs(initial, protocol)
    state = {
        "started_at": now(),
        "status": "waiting_for_checkpoint",
        "pid": os.getpid(),
        "previous_supervisor_pid": pid,
        "previous_command": command,
        "minimum_checkpoint_step": args.minimum_step,
        "original_protocol_sha256": digest(control / "protocol.json"),
        "original_deadline": (
            datetime.fromisoformat(initial["started_at"]) + timedelta(hours=initial["policy"]["max_hours"])
        ).isoformat(),
        "scope": "Execution-only optimization; preserve all training inputs, precision, loss and update schedules",
    }
    atomic_json(state_path, state)
    checkpoint = args.run / "P4/checkpoints/latest.pt"
    start = time.monotonic()
    while True:
        current = read_json(control / "status.json")
        if current["pid"] != pid or current["status"] != "running" or current["stage"] != "train_P4":
            raise RuntimeError("Supervisor changed before the checkpoint handoff")
        saved = read_checkpoint(checkpoint)
        step = saved["state"]["step"]
        numbered = checkpoint.with_name(f"step_{step:06d}.pt")
        if step >= args.minimum_step and numbered.is_file() and digest(numbered) == digest(checkpoint):
            break
        if time.monotonic() - start > 90 * 60:
            raise TimeoutError("No suitable checkpoint within 90 minutes; training left untouched")
        log(stage="waiting_for_checkpoint", saved_step=step, progress=current.get("progress"))
        time.sleep(30)
    verify_frozen_inputs(current, protocol)
    state.update(
        status="stopping_at_checkpoint",
        checkpoint=str(checkpoint),
        checkpoint_step=step,
        checkpoint_sha256=digest(checkpoint),
        previous_status=current,
        stopped_at=now(),
        previous_latest_log_step=(current.get("progress") or {}).get("step"),
        training_elapsed_seconds_before_handoff=(
            datetime.now(UTC) - datetime.fromisoformat(current["stage_started_at"])
        ).total_seconds(),
    )
    atomic_json(state_path, state)
    optimized, probe, resumed = False, None, False

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Handoff received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        log(stage="stopping_at_checkpoint", step=step)
        os.kill(pid, signal.SIGTERM)
        wait_gpu_lock()
        if digest(checkpoint) != state["checkpoint_sha256"]:
            raise RuntimeError("Checkpoint changed during handoff")
        history = args.run / "P4/training.jsonl"
        shutil.copyfile(history, directory / "pre_handoff_training.jsonl")
        rows = [json.loads(line) for line in history.read_text().splitlines() if line.strip()]
        state["replayed_uncommitted_updates"] = sum(row["step"] > step for row in rows)
        state["committed_updates_preserved"] = step
        state["status"] = "benchmarking"
        state["benchmark_started_at"] = now()
        atomic_json(state_path, state)
        benchmark_log = directory / "benchmark.log"
        with benchmark_log.open("w") as stream:
            probe = subprocess.Popen(
                [
                    str(ROOT / ".venv/bin/python"),
                    str(ROOT / "scripts/check_performance.py"),
                    "--run",
                    str(args.run.resolve()),
                    "--output",
                    str(directory),
                ],
                cwd=ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                env={
                    **os.environ,
                    "PYTHONUNBUFFERED": "1",
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                },
            )
            begin = time.monotonic()
            while probe.poll() is None:
                if time.monotonic() - begin > args.probe_timeout:
                    raise TimeoutError("Optimization benchmark exceeded its bounded time budget")
                log(stage="benchmarking", seconds=round(time.monotonic() - begin), log=str(benchmark_log))
                time.sleep(30)
            if probe.returncode:
                raise RuntimeError(
                    f"Optimization benchmark exited {probe.returncode}; original execution will resume"
                )
        plan = checked_plan(directory / "plan.json")
        optimized = plan["disable_training_checkpointing"] or plan["evaluation_batch_size"] > 1
        state["selection"] = {
            k: plan[k]
            for k in [
                "disable_training_checkpointing",
                "evaluation_batch_size",
                "measured_training_speedup",
                "measured_evaluation_speedup",
            ]
        }
    except BaseException as error:  # noqa: BLE001 -- Always restart the saved experiment after probe interruption.
        state["optimization_error"] = f"{type(error).__name__}: {error}"
        log(stage="validation_failed_original_fallback", error=state["optimization_error"])
    finally:
        if probe is not None and probe.poll() is None:
            os.killpg(probe.pid, signal.SIGTERM)
            try:
                probe.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(probe.pid, signal.SIGKILL)
                probe.wait(timeout=15)
        wait_gpu_lock()
        verify_frozen_inputs(read_json(control / "status.json"), protocol)
        resume_args = command[2:]
        if "--resume" not in resume_args:
            resume_args = [*resume_args, "--resume"]
        # Resuming must not restart the original 36-hour safety budget.
        remaining_hours = (
            datetime.fromisoformat(state["original_deadline"]) - datetime.now(UTC)
        ).total_seconds() / 3600
        if remaining_hours <= 0:
            raise TimeoutError("Original experiment deadline expired; no extra time budget granted")
        if "--max-hours" in resume_args:
            index = resume_args.index("--max-hours")
            resume_args = resume_args[:index] + resume_args[index + 2 :]
        resume_args = [*resume_args, "--max-hours", str(remaining_hours)]
        resumed_command = (
            [
                command[0],
                str(ROOT / "scripts/run_gqa_accelerated.py"),
                "--acceleration-plan",
                str(directory / "plan.json"),
                *resume_args,
            ]
            if optimized
            else [command[0], command[1], *resume_args]
        )
        log_path = (
            args.run / "logs" / ("accelerated_supervisor.log" if optimized else "fallback_supervisor.log")
        )
        with log_path.open("a") as stream:
            process = subprocess.Popen(
                resumed_command,
                cwd=ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
        state.update(
            status="resumed_accelerated" if optimized else "resumed_original",
            resumed_at=now(),
            resumed_supervisor_pid=process.pid,
            resumed_command=resumed_command,
            handoff_and_benchmark_seconds=(
                datetime.now(UTC) - datetime.fromisoformat(state["stopped_at"])
            ).total_seconds(),
        )
        atomic_json(state_path, state)
        for _ in range(30):
            if process.poll() is not None:
                raise RuntimeError(f"Resumed supervisor exited {process.returncode}; inspect {log_path}")
            current = read_json(control / "status.json")
            if current.get("pid") == process.pid and current.get("status") == "running":
                resumed = True
                state["resume_confirmed_at"] = now()
                atomic_json(state_path, state)
                break
            time.sleep(1)
        if not resumed:
            raise RuntimeError("Resumed supervisor did not publish a running heartbeat")
        log(stage=state["status"], pid=process.pid, selection=state.get("selection"))


if __name__ == "__main__":
    main()
