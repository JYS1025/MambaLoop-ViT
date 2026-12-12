#!/usr/bin/env python3
"""Preserve a GRU training checkpoint, run a read-only gate study, resume training."""

import os
import signal
import subprocess
import time
from pathlib import Path

from apply_gru_acceleration import wait_lock_release
from gru_execution_runtime import checked_plan
from run_gqa_overnight import ROOT, digest, now, read_json, save_json

from looped_vision.trainer import read_checkpoint


def main():
    run = ROOT / "artifacts/gru_gating/runs/100k_seed42"
    out = ROOT / "reports/gru_gating/gate_collapse_100k"
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "handoff.json"
    if state_path.exists():
        raise FileExistsError("A gate study handoff already exists")
    status = read_json(run / "control/status.json")
    if status["status"] != "running" or status["stage"] != "k3_train":
        raise ValueError("Expected the running GRU K3 stage")
    pid = status["pid"]
    command = Path(f"/proc/{pid}/cmdline").read_bytes().decode().strip("\0").split("\0")
    if len(command) < 2 or Path(command[1]).resolve() != ROOT / "scripts/run_gru_execution.py":
        raise ValueError("Unexpected supervisor command")
    plan = Path(status["execution_plan"])
    checked_plan(plan)
    protocol = read_json(run / "control/protocol.json")
    if any(digest(p) != h for p, h in protocol["bound_files"].items()):
        raise ValueError("A frozen experiment input changed")
    latest = run / "k3/checkpoints/latest.pt"
    saved = read_checkpoint(latest)
    if saved["state"]["step"] < 500:
        raise ValueError("Wait for the K3 step500 recovery checkpoint")
    state = {
        "status": "stopping_for_read_only_study",
        "started_at": now(),
        "previous_supervisor_pid": pid,
        "previous_command": command,
        "checkpoint_step": saved["state"]["step"],
        "execution_plan": str(plan),
    }
    save_json(state_path, state)
    python = ROOT / ".venv/bin/python"
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src") + ":" + str(ROOT),
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    child = None

    def interrupt(_number, _frame):
        raise KeyboardInterrupt("Read-only gate study interrupted")

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    try:
        os.kill(pid, signal.SIGTERM)
        wait_lock_release(ROOT / "artifacts/locks/qwen35_gpu0.lock")
        wait_lock_release(ROOT / "artifacts/locks/gru_100k_seed42.queue.lock")
        saved = read_checkpoint(latest)
        os.link(latest, out / "preserved_k3_checkpoint.pt")
        (out / "pre_study_k3_training.jsonl").write_bytes((run / "k3/training.jsonl").read_bytes())
        state.update(
            status="waiting_for_diagnostic_script",
            checkpoint_step=saved["state"]["step"],
            samples_seen=saved["state"]["samples_seen"],
            checkpoint_sha256=digest(latest),
        )
        save_json(state_path, state)
        began = time.monotonic()
        while not (out / "ready.json").exists():
            if time.monotonic() - began > 600:
                raise TimeoutError("Diagnostic not ready within10min; resume training")
            time.sleep(2)
        ready = read_json(out / "ready.json")
        script = ROOT / "scripts/diagnose_gru_gate.py"
        if digest(script) != ready["script_sha256"]:
            raise ValueError("Diagnostic source differs from the reviewed source")
        with (out / "diagnostic.log").open("w") as stream:
            child = subprocess.Popen(
                [str(python), str(script), "--output", str(out)],
                cwd=ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            state.update(status="diagnosing", diagnostic_pid=child.pid, script_sha256=digest(script))
            save_json(state_path, state)
            code = child.wait(timeout=3600)
        if code:
            raise RuntimeError(f"Gate diagnostic exited with code {code}")
        state["diagnostic_complete"] = read_json(out / "results.json")["status"] == "complete"
    except BaseException as error:  # noqa: BLE001 -- every diagnostic failure must restore the training job
        state["diagnostic_error"] = f"{type(error).__name__}: {error}"
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=15)
    finally:
        wait_lock_release(ROOT / "artifacts/locks/qwen35_gpu0.lock")
        wait_lock_release(ROOT / "artifacts/locks/gru_100k_seed42.queue.lock")
        with (out / "training_resume.log").open("a") as stream:
            resumed = subprocess.Popen(
                command,
                cwd=ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        state.update(status="training_resumed", resumed_at=now(), production_supervisor_pid=resumed.pid)
        save_json(state_path, state)


if __name__ == "__main__":
    main()
