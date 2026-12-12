#!/usr/bin/env python3
"""Recheck K3 in isolation, then resume the same queue with a safe exact plan."""

import os
import signal
import subprocess
from pathlib import Path

from gru_execution_runtime import checked_plan
from run_gqa_overnight import ROOT, digest, now, read_json, save_json


def main():
    output = ROOT / "reports/gru_gating/execution_optimization"
    run = ROOT / "artifacts/gru_gating/runs/100k_seed42"
    fallback = output / "validation/plan.json"
    checked_plan(fallback)
    state_path = output / "isolated_recheck.json"
    state = read_json(state_path)
    state.update(status="validating_isolated_k3", started_at=now())
    save_json(state_path, state)
    python = ROOT / ".venv/bin/python"
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src") + ":" + str(ROOT),
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    child, deployment = None, fallback
    try:
        with (output / "isolated_k3.log").open("w") as stream:
            child = subprocess.Popen(
                [
                    str(python),
                    str(ROOT / "scripts/validate_gru_isolated.py"),
                    "--checkpoint",
                    str(output / "preserved_checkpoint.pt"),
                    "--condition",
                    "k3",
                    "--output",
                    str(output / "isolated_k3"),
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
            state["validation_pid"] = child.pid
            save_json(state_path, state)
            code = child.wait(timeout=1800)
        if code:
            raise RuntimeError(f"Isolated validation exited with code {code}")
        original_path, isolated_path = (
            output / "validation/validation.json",
            output / "isolated_k3/validation.json",
        )
        original, isolated = read_json(original_path), read_json(isolated_path)
        if original["status"] != "complete" or isolated["status"] != "complete":
            raise ValueError("Incomplete validation evidence")
        for field in ["checkpoint_sha256", "sample_ids", "dev_ids", "steps_per_policy"]:
            if original[field] != isolated[field]:
                raise ValueError(f"Isolated inputs differ: {field}")
        cases = {"k2": original["cases"]["k2"], "k3": isolated["cases"]["k3"]}
        common = [name for name in cases["k2"] if all(cases[k][name]["accepted"] for k in cases)]
        selected = min(common, key=lambda name: sum(cases[k][name]["median_update_seconds"] for k in cases))
        aggregate = {
            **original,
            "cases": cases,
            "selected": selected,
            "measurement": "Each condition measured in a fresh process; no preceding model resident",
            "evidence": {str(p): digest(p) for p in [original_path, isolated_path]},
            "assembled_at": now(),
        }
        aggregate_path = output / "deployment_validation.json"
        save_json(aggregate_path, aggregate)
        workers = 3 if "three" in selected else 2 if "two" in selected else 1
        cache = selected.endswith("cached")
        old_plan = read_json(fallback)
        implementations = {
            **old_plan["implementation_sha256"],
            str(ROOT / "scripts/validate_gru_isolated.py"): digest(ROOT / "scripts/validate_gru_isolated.py"),
            str(Path(__file__).resolve()): digest(Path(__file__).resolve()),
        }
        plan = {
            **old_plan,
            "selected": selected,
            "workers": workers,
            "cache_nf4": cache,
            "validation": str(aggregate_path),
            "validation_sha256": digest(aggregate_path),
            "implementation_sha256": implementations,
        }
        deployment = output / "deployment_plan.json"
        save_json(deployment, plan)
        checked_plan(deployment)
        state.update(
            selected=selected,
            workers=workers,
            cache_nf4=cache,
            isolated_measurements_used=True,
            plan=str(deployment),
        )
    except BaseException as error:  # noqa: BLE001 -- always resume the validated fallback on a probe failure
        state["error"] = f"{type(error).__name__}: {error}"
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=15)
        deployment = fallback
    finally:
        with (output / "deployment.launch.log").open("a") as stream:
            command = [
                str(python),
                str(ROOT / "scripts/run_gru_execution.py"),
                "--execution-plan",
                str(deployment),
                "--output",
                str(run),
            ]
            supervisor = subprocess.Popen(
                command,
                cwd=ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        state.update(
            status="resumed",
            production_supervisor_pid=supervisor.pid,
            command=command,
            deployment_plan=str(deployment),
            resumed_at=now(),
        )
        save_json(state_path, state)
        save_json(output / "deployment.launch.json", state)


if __name__ == "__main__":
    main()
