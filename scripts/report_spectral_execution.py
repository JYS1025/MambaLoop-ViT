#!/usr/bin/env python3
"""Select an exact execution policy with measured allocator headroom."""

import argparse
import json
from pathlib import Path

from looped_vision.gqa_data import file_hash
from looped_vision.trainer import atomic_json

POLICIES = {
    "serial": (1, False),
    "serial_cached": (1, True),
    "parallel_two": (2, False),
    "parallel_two_cached": (2, True),
    "parallel_three_cached": (3, True),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, default=Path("reports/window_spectral/execution_optimization")
    )
    parser.add_argument("--max-reserved-gib", type=float, default=14.0)
    args = parser.parse_args()
    directory = args.directory.resolve()
    report = json.loads((directory / "validation.json").read_text())
    if report["status"] != "complete":
        raise ValueError("Validation must finish before selecting production execution")
    accepted = [
        name
        for name in POLICIES
        if all(
            case[name]["accepted"] and case[name]["memory"]["peak_reserved_gib"] <= args.max_reserved_gib
            for case in report["cases"].values()
        )
    ]
    selected = min(
        accepted,
        key=lambda name: sum(case[name]["median_update_seconds"] for case in report["cases"].values()),
    )
    decision = {
        "selected": selected,
        "max_reserved_gib": args.max_reserved_gib,
        "reason": "Fastest common bitwise-exact policy leaving at least2GiB below the configured16GiB allocator budget",
        "conditions": {},
        "benchmark_fastest_before_headroom_constraint": report["selected"],
    }
    for condition, case in report["cases"].items():
        reference, chosen = case["serial"], case[selected]
        decision["conditions"][condition] = {
            "reference_seconds_per_update": reference["median_update_seconds"],
            "selected_seconds_per_update": chosen["median_update_seconds"],
            "speedup": reference["median_update_seconds"] / chosen["median_update_seconds"],
            "peak_reserved_gib": chosen["memory"]["peak_reserved_gib"],
            "bitwise_exact": chosen["exact"],
            "dev_nll_abs_difference": chosen["dev_nll_abs_difference"],
            "dev_predictions_identical": chosen["dev_predictions_identical"],
        }
    atomic_json(directory / "deployment_selection.json", decision)
    path = directory / "plan.json"
    if (directory / "plan.automatic.json").exists():
        raise FileExistsError("Deployment selection was already recorded")
    plan = json.loads(path.read_text())
    atomic_json(directory / "plan.automatic.json", plan)
    workers, cache = POLICIES[selected]
    plan.update(
        selected=selected, workers=workers, cache_nf4=cache, deployment_max_reserved_gib=args.max_reserved_gib
    )
    for implementation in [Path(__file__).resolve(), directory / "deployment_selection.json"]:
        plan["implementation_sha256"][str(implementation)] = file_hash(implementation)
    atomic_json(path, plan)
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
