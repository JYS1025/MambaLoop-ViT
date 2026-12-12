#!/usr/bin/env python3
"""Resume the unchanged GRU queue with a validated execution-only backend."""

import argparse
import sys
from pathlib import Path

import run_gru_100k as original
from gru_execution_runtime import checked_plan
from run_gqa_overnight import ROOT, Stage, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/gru_gating/runs/100k_seed42")
    args = parser.parse_args()
    run, path = args.output.resolve(), args.execution_plan.resolve()
    plan = checked_plan(path)
    expected_hash = digest(path)
    base = original.Supervisor

    class ExecutionSupervisor(base):
        def persist(self):
            self.state.update(
                execution_plan=str(path),
                execution_plan_sha256=expected_hash,
                execution_workers=plan["workers"],
                cache_frozen_nf4=plan["cache_nf4"],
            )
            super().persist()

        def guard(self):
            super().guard()
            if digest(path) != expected_hash:
                raise RuntimeError("Validated GRU execution plan changed")
            checked_plan(path)

        def execute(self, stage):
            command = list(map(str, stage.command))
            if command[1:4] == ["-m", "experiments.gru_gating.cli", "train"]:
                stage = Stage(
                    stage.name,
                    [
                        command[0],
                        ROOT / "scripts/gru_accelerated_vqa.py",
                        "--execution-plan",
                        path,
                        *command[3:],
                    ],
                    stage.artifacts,
                    stage.progress,
                )
            return super().execute(stage)

    original.Supervisor = ExecutionSupervisor
    sys.argv = [sys.argv[0], "--output", str(run), "--resume"]
    original.main()


if __name__ == "__main__":
    main()
