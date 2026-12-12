#!/usr/bin/env python3
"""Resume the identical locked experiment with separately audited execution changes."""

import argparse
import sys
from pathlib import Path

import run_gqa_overnight as original
from performance_runtime import checked_plan, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acceleration-plan", required=True, type=Path)
    args, remaining = parser.parse_known_args()
    plan_path = args.acceleration_plan.resolve()
    checked_plan(plan_path)
    expected = digest(plan_path)
    base = original.Supervisor
    make_report = original.make_report

    def accelerated_report(output, cases, counts):
        make_report(output, cases, counts)
        plan = checked_plan(plan_path)
        with (Path(output) / "REPORT.txt").open("a") as stream:
            stream.write(
                "\nExecution optimization was validated separately and applied at a saved P4 boundary.\n"
                f"Plan: {plan_path}\n"
                f"Disable activation checkpointing: {plan['disable_training_checkpointing']}\n"
                f"Evaluation batch size: {plan['evaluation_batch_size']}\n"
                "Training microbatch/effective batch, precision, data, optimizer, and loss are unchanged.\n"
                "P0-P3 and P4 training wall times/VRAM use different execution policies; do not attribute\n"
                "their difference solely to architecture. Benchmark and handoff overhead are recorded separately.\n"
                "Earlier P0-P3 dev metrics used batch=1; all final conditions use common validated batching.\n"
                f"Handoff details: {plan_path.parent / 'handoff.json'}\n"
            )

    class AcceleratedSupervisor(base):
        def persist(self):
            self.state["execution_acceleration_plan"] = str(plan_path)
            self.state["execution_acceleration_plan_sha256"] = expected
            super().persist()

        def guard(self):
            super().guard()
            if digest(plan_path) != expected:
                raise RuntimeError("Validated acceleration plan changed")
            checked_plan(plan_path)

        def execute(self, stage):
            command = list(map(str, stage.command))
            if (
                len(command) > 3
                and command[1:3] == ["-m", "looped_vision.train_vqa"]
                and command[3] in {"train", "evaluate"}
            ):
                stage = original.Stage(
                    stage.name,
                    [
                        command[0],
                        str(original.ROOT / "scripts/accelerated_vqa.py"),
                        "--acceleration-plan",
                        str(plan_path),
                        *command[3:],
                    ],
                    stage.artifacts,
                    stage.progress,
                )
            return super().execute(stage)

    original.Supervisor = AcceleratedSupervisor
    original.make_report = accelerated_report
    sys.argv = [sys.argv[0], *remaining]
    original.main()


if __name__ == "__main__":
    main()
