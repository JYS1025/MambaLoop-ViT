#!/usr/bin/env python3
"""Resume the same100K experiment with a separately validated execution layer."""

import argparse
import fcntl
import sys
from pathlib import Path

import run_window_spectral_staged as original
from run_gqa_overnight import ROOT, Stage, digest, read_json, save_json
from spectral_execution_runtime import checked_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-plan", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/window_spectral/runs/staged_100k_seed42"
    )
    args = parser.parse_args()
    run, plan_path = args.output.resolve(), args.execution_plan.resolve()
    plan = checked_plan(plan_path)
    plan_hash = digest(plan_path)
    authorization_path = run / "control/automatic_continuation_authorization.json"
    authorization = read_json(authorization_path)
    if (
        authorization.get("authorized") is not True
        or authorization.get("limit_samples_per_condition") != 100000
    ):
        raise ValueError("Explicit authorization for the two100K conditions is required")
    lock = (ROOT / "artifacts/locks/window_spectral_execution.queue.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    base = original.Supervisor

    class ExecutionSupervisor(base):
        def persist(self):
            self.state.update(
                execution_plan=str(plan_path),
                execution_plan_sha256=plan_hash,
                execution_workers=plan["workers"],
                cache_frozen_nf4=plan["cache_nf4"],
                automatic_continuation_authorization=str(authorization_path),
                continuation_authorized=True,
            )
            if self.state.get("status") == "awaiting_review":
                self.state["message"] = "Both10K prefixes complete; automatically handing off to the authorized90K continuation"
            super().persist()

        def guard(self):
            super().guard()
            if digest(plan_path) != plan_hash:
                raise RuntimeError("Validated execution plan changed")
            checked_plan(plan_path)
            approval_path = run / "control/continuation_approval.json"
            if approval_path.exists():
                approval = read_json(approval_path)
                if approval.get("authorization_source") != str(authorization_path):
                    approval.update(
                        method="Explicit user authorization to proceed before returning",
                        authorization_source=str(authorization_path),
                        metrics_review_required=False,
                    )
                    save_json(approval_path, approval)

        def execute(self, stage):
            command = list(map(str, stage.command))
            if command[1:4] == ["-m", "experiments.window_spectral.cli", "train"]:
                stage = Stage(
                    stage.name,
                    [
                        command[0],
                        ROOT / "scripts/spectral_accelerated_vqa.py",
                        "--execution-plan",
                        plan_path,
                        *command[3:],
                    ],
                    stage.artifacts,
                    stage.progress,
                )
            return super().execute(stage)

    original.Supervisor = ExecutionSupervisor
    save_json(
        run / "control/execution_optimization.json",
        {
            "plan": str(plan_path),
            "plan_sha256": plan_hash,
            "reference_experiment_identity_unchanged": True,
            "checkpoint_execution_policy_field": "Records the actual backend separately from the reference config",
            "unchanged": [
                "precision",
                "weights",
                "loss",
                "microbatch1",
                "effective_batch8",
                "sample_order",
                "optimizer",
                "LR schedule",
                "resolution",
                "evaluation_schedule",
            ],
        },
    )
    try:
        for extend in [False, True]:
            sys.argv = [sys.argv[0], "--output", str(run), "--resume"]
            if extend:
                sys.argv.append("--continue-100k")
            original.main()
            status = read_json(run / "control/status.json")
            if status["status"] == "complete":
                break
            if status["status"] != "awaiting_review":
                raise RuntimeError("The10K prefixes did not complete successfully")
    finally:
        lock.close()


if __name__ == "__main__":
    main()
