#!/usr/bin/env python3
"""Run an original research command with a validated execution-only plan."""

import argparse
import json
import sys
from pathlib import Path

from performance_runtime import checked_plan, digest, install


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acceleration-plan", required=True, type=Path)
    args, remaining = parser.parse_known_args()
    plan = checked_plan(args.acceleration_plan)
    print(
        json.dumps(
            {
                "execution_acceleration_plan": str(args.acceleration_plan.resolve()),
                "plan_sha256": digest(args.acceleration_plan),
                "training_microbatch": 1,
                "disable_training_checkpointing": plan["disable_training_checkpointing"],
                "evaluation_batch_size": plan["evaluation_batch_size"],
                "unchanged": [
                    "weights",
                    "precision",
                    "data",
                    "loss objective",
                    "sample order",
                    "optimizer",
                    "LR schedule",
                ],
            }
        ),
        flush=True,
    )
    cli = install(plan, None)
    sys.argv = [sys.argv[0], *remaining]
    cli.main()


if __name__ == "__main__":
    main()
