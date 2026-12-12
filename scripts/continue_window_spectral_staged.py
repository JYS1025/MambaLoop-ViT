#!/usr/bin/env python3
"""Queue already-authorized100K continuation without interrupting a running10K prefix."""

import argparse
import signal
import time
from pathlib import Path

from run_gqa_overnight import ROOT, Stage, Supervisor, digest, now, read_json, save_json


def ready_for_continuation(state, review_exists):
    if state.get("status") in {"failed", "stopped"}:
        raise RuntimeError("Predecessor failed/stopped; automatic continuation is cancelled")
    if state.get("status") == "complete":
        return False
    if state.get("status") != "awaiting_review":
        return False
    if not {"primary_to_10000", "k1_to_10000"} <= state.get("completed_stages", {}).keys():
        raise ValueError("Both10K prefixes must finish successfully before continuation")
    if not review_exists:
        raise ValueError("The10K comparison must exist before continuation")
    return True


def supervisor_alive(pid):
    if not pid:
        return False
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes()
    except FileNotFoundError:
        return False
    # An exited process may remain a zombie; its cmdline is empty. Also avoid
    # mistaking a reused PID for the original supervisor.
    return b"run_window_spectral_staged.py" in command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, default=ROOT / "artifacts/window_spectral/runs/staged_100k_seed42"
    )
    args = parser.parse_args()
    run = args.run.resolve()
    control = run / "control"
    authorization_path = control / "automatic_continuation_authorization.json"
    authorization = read_json(authorization_path)
    if (
        authorization.get("authorized") is not True
        or authorization.get("limit_samples_per_condition") != 100000
    ):
        raise ValueError("Explicit authorization for this100K continuation is required")
    if authorization.get("run") != str(run):
        raise ValueError("Continuation authorization belongs to another run")
    output = run / "continuation_queue"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("A continuation queue already exists; inspect its status")
    supervisor = Supervisor(output, poll=15, stage_hours=96, max_hours=120)
    supervisor.acquire(ROOT / "artifacts/locks/window_spectral_auto_continue_seed42.queue.lock")
    files = [
        authorization_path,
        control / "protocol.json",
        ROOT / "scripts/continue_window_spectral_staged.py",
        ROOT / "scripts/run_window_spectral_staged.py",
        ROOT / "scripts/run_gqa_overnight.py",
    ]
    supervisor.bound = {str(path): digest(path) for path in files}
    original_guard = supervisor.guard

    def guard():
        original_guard()
        approval_path = control / "continuation_approval.json"
        if approval_path.exists():
            approval = read_json(approval_path)
            if approval.get("authorization_source") != str(authorization_path):
                # The frozen staged runner creates this flag record at resume.
                # Clarify that approval was given in advance, before viewing metrics.
                approval.update(
                    method="Explicit user authorization to proceed before returning",
                    authorization_source=str(authorization_path),
                    metrics_review_required=False,
                    policy_updated_at=authorization["authorized_at"],
                )
                save_json(approval_path, approval)

    supervisor.guard = guard
    supervisor.state.update(
        status="queued",
        stage="wait_for_10k_prefixes",
        run=str(run),
        authorization=str(authorization_path),
        limit_samples_per_condition=100000,
    )

    def stop(_number, _frame):
        raise KeyboardInterrupt("Automatic continuation stopped")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        began = time.monotonic()
        while True:
            supervisor.guard()
            state = read_json(control / "status.json")
            supervisor.state["predecessor"] = {
                key: state.get(key) for key in ["status", "stage", "condition", "progress", "heartbeat_at"]
            }
            supervisor.persist()
            if state.get("status") == "complete":
                supervisor.state.update(status="complete", stage="already_complete", finished_at=now())
                supervisor.persist()
                return
            ready = ready_for_continuation(state, (run / "comparison_10k.json").is_file())
            alive = supervisor_alive(state.get("pid"))
            if ready and not alive:
                break
            if not ready and not alive:
                raise RuntimeError("Predecessor exited without successful10K completion")
            if time.monotonic() - began > 24 * 3600:
                raise TimeoutError("The10K prefix queue did not complete within24 hours")
            time.sleep(15)
        supervisor.execute(
            Stage(
                "continue_to_100k",
                [
                    ROOT / ".venv/bin/python",
                    ROOT / "scripts/run_window_spectral_staged.py",
                    "--output",
                    run,
                    "--resume",
                    "--continue-100k",
                ],
                [run / "comparison_100k.json", control / "status.json"],
            )
        )
        if read_json(control / "status.json").get("status") != "complete":
            raise RuntimeError("Continuation exited without completing both100K conditions")
        supervisor.state.update(
            status="complete",
            stage="complete",
            finished_at=now(),
            comparison=str(run / "comparison_100k.json"),
        )
        supervisor.persist()
    except BaseException as error:
        supervisor.terminate_child()
        supervisor.state.update(
            status="stopped" if isinstance(error, KeyboardInterrupt) else "failed",
            error=f"{type(error).__name__}: {error}",
            stopped_at=now(),
        )
        supervisor.persist()
        raise
    finally:
        if supervisor.lock:
            supervisor.lock.close()


if __name__ == "__main__":
    main()
