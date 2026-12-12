#!/usr/bin/env python3
"""Checkpoint-boundary GRU acceleration with automatic reference fallback."""

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from gru_execution_runtime import checked_plan
from run_gqa_overnight import ROOT, digest

from looped_vision.trainer import atomic_json, read_checkpoint


def read_json(path):
    return json.loads(Path(path).read_text())


def wait_lock_release(path, timeout=120):
    started = time.monotonic()
    with Path(path).open("a+") as stream:
        while True:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(stream, fcntl.LOCK_UN)
                return
            except BlockingIOError:
                if time.monotonic() - started > timeout:
                    raise TimeoutError(f"Lock did not release: {path}")
                time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "artifacts/gru_gating/runs/100k_seed42")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-step", type=int, default=125)
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh handoff directory")
    output.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / "artifacts/locks/gru_acceleration_handoff.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = run / "control/status.json"
    status, protocol = read_json(status_path), read_json(run / "control/protocol.json")
    if status["status"] != "running" or status["stage"] != "k2_train":
        raise ValueError("Expected the running sequential GRU K2 stage")
    supervisor_pid = status["pid"]
    command = Path(f"/proc/{supervisor_pid}/cmdline").read_bytes().decode().strip("\0").split("\0")
    if len(command) < 2 or Path(command[1]).resolve() != ROOT / "scripts/run_gru_100k.py":
        raise ValueError("Unexpected supervisor command; refusing to signal it")
    for name, expected in protocol["bound_files"].items():
        if digest(name) != expected:
            raise ValueError(f"Frozen input changed: {name}")
    state = {
        "status": "waiting_for_checkpoint",
        "pid": os.getpid(),
        "started_at": datetime.now(UTC).isoformat(),
        "previous_supervisor_pid": supervisor_pid,
        "minimum_step": args.minimum_step,
        "run": str(run),
        "precision_and_reference_identity_unchanged": True,
    }
    state_path = output / "handoff.json"
    atomic_json(state_path, state)
    latest = run / "k2/checkpoints/latest.pt"
    started = time.monotonic()
    while True:
        status = read_json(status_path)
        if status["pid"] != supervisor_pid or status["status"] != "running":
            raise RuntimeError("Original supervisor changed; training was left untouched")
        saved = read_checkpoint(latest)
        step = saved["state"]["step"]
        numbered = latest.with_name(f"step_{step:06d}.pt")
        if step >= args.minimum_step and numbered.is_file() and digest(numbered) == digest(latest):
            break
        if time.monotonic() - started > 1800:
            raise TimeoutError("No new checkpoint in 30 minutes; training was left untouched")
        state.update(saved_step=step, progress=status.get("progress"))
        atomic_json(state_path, state)
        time.sleep(15)
    stopped, optimized, probe = False, False, None

    def interrupt(_number, _frame):
        raise KeyboardInterrupt("Acceleration handoff interrupted")

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src") + ":" + str(ROOT),
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    python = ROOT / ".venv/bin/python"
    try:
        stopped = True
        os.kill(supervisor_pid, signal.SIGTERM)
        wait_lock_release(ROOT / "artifacts/locks/qwen35_gpu0.lock")
        wait_lock_release(ROOT / "artifacts/locks/gru_100k_seed42.queue.lock")
        saved = read_checkpoint(latest)
        os.link(latest, output / "preserved_checkpoint.pt")
        shutil.copy2(run / "k2/training.jsonl", output / "pre_handoff_training.jsonl")
        rows = [json.loads(line) for line in (output / "pre_handoff_training.jsonl").read_text().splitlines()]
        state.update(
            status="validating",
            checkpoint_step=saved["state"]["step"],
            checkpoint_sha256=digest(latest),
            checkpoint=str(latest),
            replayed_uncommitted_updates=sum(r["step"] > saved["state"]["step"] for r in rows),
            validation_started_at=datetime.now(UTC).isoformat(),
        )
        atomic_json(state_path, state)
        validation = output / "validation"
        with (output / "validation.log").open("w") as stream:
            probe = subprocess.Popen(
                [
                    str(python),
                    str(ROOT / "scripts/validate_gru_execution.py"),
                    "--checkpoint",
                    str(output / "preserved_checkpoint.pt"),
                    "--output",
                    str(validation),
                    "--steps",
                    "6",
                ],
                cwd=ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            state["validation_pid"] = probe.pid
            atomic_json(state_path, state)
            code = probe.wait(timeout=2400)
        if code:
            raise RuntimeError(f"Validation exited with code {code}; resuming the reference backend")
        plan_path = validation / "plan.json"
        plan = checked_plan(plan_path)
        optimized = plan["workers"] > 1 or plan["cache_nf4"]
        state.update(
            selected=plan["selected"],
            workers=plan["workers"],
            cache_nf4=plan["cache_nf4"],
            plan=str(plan_path),
            plan_sha256=digest(plan_path),
        )
    except BaseException as error:  # noqa: BLE001 -- every failed probe must resume training, including Ctrl-C
        state["validation_error"] = f"{type(error).__name__}: {error}"
        if probe is not None and probe.poll() is None:
            os.killpg(probe.pid, signal.SIGTERM)
            try:
                probe.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(probe.pid, signal.SIGKILL)
                probe.wait(timeout=15)
        optimized = False
    finally:
        if stopped:
            wait_lock_release(ROOT / "artifacts/locks/qwen35_gpu0.lock")
            wait_lock_release(ROOT / "artifacts/locks/gru_100k_seed42.queue.lock")
            if optimized:
                resume = [
                    python,
                    ROOT / "scripts/run_gru_execution.py",
                    "--execution-plan",
                    output / "validation/plan.json",
                    "--output",
                    run,
                ]
            else:
                resume = [python, ROOT / "scripts/run_gru_100k.py", "--output", run, "--resume"]
            with (output / "production.launch.log").open("a") as stream:
                worker = subprocess.Popen(
                    list(map(str, resume)),
                    cwd=ROOT,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            state.update(
                status="resumed_optimized" if optimized else "resumed_reference",
                production_supervisor_pid=worker.pid,
                command=list(map(str, resume)),
                resumed_at=datetime.now(UTC).isoformat(),
            )
            atomic_json(state_path, state)
            atomic_json(output / "production.launch.json", state)
        lock.close()


if __name__ == "__main__":
    main()
