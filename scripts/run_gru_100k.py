#!/usr/bin/env python3
"""Bounded GRU K2 then K3 training; preserve 100K horizons and existing controls."""

import argparse
import json
import math
import signal
import tarfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

from run_gqa_overnight import ROOT, Stage, Supervisor, digest, now, read_json, save_json
from run_window_spectral_pilot import preserve_initial

CONFIGS = {f"k{k}": ROOT / f"experiments/gru_gating/configs/gru_k{k}_100k.json" for k in (2, 3)}


def verify_configs(configs, baseline):
    k2, k3 = configs["k2"], configs["k3"]
    if k3 != {**k2, "loop": {**k2["loop"], "loops": 3}}:
        raise ValueError("K2/K3 must differ only in loop count")
    if k2["loop"] != {"start": 12, "stop": 20, "loops": 2}:
        raise ValueError("Expected blocks 12-19 and K2")
    if {k: v for k, v in k2.items() if k != "gate"} != baseline:
        raise ValueError("GRU must match the completed naive K2 reference configuration")
    base = k2["training"]
    if k2["train_limit"] != 100000 or base["epochs"] != 1 or base["gradient_accumulation"] != 8:
        raise ValueError("Expected 100K QA, one epoch, effective batch 8")
    if base["parallel_examples"] != 1:
        raise ValueError("Only sequential microbatch-one GRU execution has been validated")


def inspect_completed_run(run, baseline):
    summary = read_json(run / "summary.json")
    state = summary["state"]
    if state["status"] != "complete" or state["samples_seen"] != 100000 or state["step"] != 12500:
        raise ValueError("GRU did not finish the planned 100K exposure")
    if summary["trainable_parameters"] != 3507329:
        raise ValueError("Wrong LoRA + GRU trainable parameter count")
    rows = [json.loads(line) for line in (run / "training.jsonl").read_text().splitlines() if line.strip()]
    if [r["step"] for r in rows] != list(range(1, 12501)):
        raise ValueError("Missing/duplicate optimizer steps")
    if any(not math.isfinite(r[k]) for r in rows for k in ["answer_nll", "gradient_norm_before_clip"]):
        raise ValueError("Nonfinite training trace")
    if len({qid for r in rows for qid in r["sample_ids"]}) != 100000:
        raise ValueError("Wrong number of distinct training questions")
    reference_rows = [json.loads(line) for line in (baseline / "training.jsonl").read_text().splitlines()]
    for field in ["sample_ids"]:
        if [r[field] for r in rows] != [r[field] for r in reference_rows]:
            raise ValueError("GRU training sample order differs from naive reference")
    identity, reference = read_json(run / "experiment.json"), read_json(baseline / "experiment.json")
    if identity["splits"] != reference["splits"]:
        raise ValueError("GRU/reference split audits differ")
    if identity["model"]["initial_lora_sha256"] != reference["model"]["initial_trainable_sha256"]:
        raise ValueError("GRU/reference initial LoRA tensors differ")
    if identity["model"]["precision"] != reference["model"]["precision"]:
        raise ValueError("GRU/reference precision differs")
    # Keep every reference LoRA group; append gate decay/no-decay groups.
    if any(
        len(row["learning_rates"]) != len(ref["learning_rates"]) + 2
        or row["learning_rates"][: len(ref["learning_rates"])] != ref["learning_rates"]
        for row, ref in zip(rows, reference_rows, strict=True)
    ):
        raise ValueError("LoRA learning-rate horizon differs from naive reference")
    dev = [read_json(path) for path in sorted(run.glob("dev_step_*.json"))]
    if [d["state"]["samples_seen"] for d in dev] != [5000, 10000, 30000, 50000, 100000]:
        raise ValueError("Missing planned dev milestones")
    return {
        "summary": summary,
        "matching_checks_passed": True,
        "dev": [
            {
                "samples_seen": d["state"]["samples_seen"],
                "accuracy": d["metrics"]["accuracy"],
                "answer_nll": d["metrics"]["answer_nll"],
            }
            for d in dev
        ],
    }


def main():
    from experiments.gru_gating.config import load_config
    from experiments.window_spectral.config import load_config as load_reference_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/gru_gating/runs/100k_seed42")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError("Use a fresh queue directory or explicitly resume")
    configs = {name: load_config(path) for name, path in CONFIGS.items()}
    baseline_config = load_reference_config(
        ROOT / "experiments/window_spectral/configs_100k/primary_100k.json"
    )
    verify_configs(configs, baseline_config)
    supervisor = Supervisor(output, poll=20, stage_hours=40, max_hours=84)
    supervisor.acquire(ROOT / "artifacts/locks/gru_100k_seed42.queue.lock")
    protocol_path = supervisor.control / "protocol.json"
    if args.resume:
        protocol, previous = read_json(protocol_path), read_json(supervisor.control / "status.json")
        if previous["status"] == "complete":
            print(json.dumps(previous, indent=2))
            return
        if protocol["configs"] != configs:
            raise ValueError("Resumed queue configurations changed")
        supervisor.bound = protocol["bound_files"]
        supervisor.state["completed_stages"] = previous["completed_stages"]
        supervisor.max_seconds = (
            datetime.fromisoformat(protocol["deadline"]) - datetime.now(UTC)
        ).total_seconds()
    else:
        files = [
            *sorted((ROOT / "src/looped_vision").glob("*.py")),
            *sorted((ROOT / "experiments/window_spectral").glob("*.py")),
            *sorted((ROOT / "experiments/gru_gating").glob("*.py")),
            *CONFIGS.values(),
            ROOT / "scripts/preflight_gru_training.py",
            Path(__file__).resolve(),
            ROOT / "scripts/run_gqa_overnight.py",
            ROOT / "scripts/run_window_spectral_pilot.py",
            ROOT / "configs/gqa_naive_100k.json",
            ROOT / "upstream.lock.json",
            ROOT / "requirements.lock.txt",
            Path(configs["k2"]["adapter"]["init_cache"]),
            Path(configs["k2"]["training"]["train_manifest"]),
            Path(configs["k2"]["training"]["dev_manifest"]),
        ]
        supervisor.bound = {str(path): digest(path) for path in files}
        archive = supervisor.control / "source_snapshot.tar.gz"
        with tarfile.open(archive, "w:gz") as stream:
            for path in files:
                if "artifacts" not in path.parts:
                    stream.add(path, arcname=str(path.relative_to(ROOT)))
        protocol = {
            "created_at": now(),
            "configs": configs,
            "order": list(CONFIGS),
            "train_examples_per_condition": 100000,
            "updates_per_condition": 12500,
            "dev_milestones": [5000, 10000, 30000, 50000, 100000],
            "execution": "sequential microbatch1; accumulation8; FP32 vision/gate; NF4 frozen decoder",
            "authorization": "User requested GRU training; K2 then K3, each at the existing 100K horizon",
            "failure_policy": "Stop on failure/OOM/nonfinite gradients/input changes; no blind retries",
            "final_test_policy": "No final/test inference; predetermined dev evaluations only",
            "source_snapshot_sha256": digest(archive),
            "bound_files": supervisor.bound,
            "deadline": (datetime.now(UTC) + timedelta(hours=84)).isoformat(),
        }
        save_json(protocol_path, protocol)
    original_guard = supervisor.guard

    def guard():
        original_guard()
        for name in CONFIGS:
            preserve_initial(output / name)

    supervisor.guard = guard
    supervisor.state.update(
        protocol=str(protocol_path),
        planned_order=list(CONFIGS),
        horizon_samples=100000,
        preflight_required=True,
    )

    def stop(_number, _frame):
        raise KeyboardInterrupt("GRU queue stop requested")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    python = ROOT / ".venv/bin/python"
    try:
        preflight = output / "control/gpu_preflight.json"
        supervisor.execute(
            Stage(
                "gpu_preflight",
                [python, ROOT / "scripts/preflight_gru_training.py", "--output", preflight],
                [preflight],
            )
        )
        if read_json(preflight)["status"] != "complete":
            raise ValueError("GPU preflight did not complete")
        for name, config_path in CONFIGS.items():
            run = output / name
            supervisor.state["condition"] = name
            command = [
                python,
                "-m",
                "experiments.gru_gating.cli",
                "train",
                "--config",
                config_path,
                "--output",
                run,
            ]
            # Run three optimizer updates, then verify actual CLI checkpoint resume.
            for stage, stop_step in [("smoke", 3), ("train", None)]:
                actual = list(command)
                if (run / "checkpoints/latest.pt").exists():
                    actual += ["--resume", run / "checkpoints/latest.pt"]
                if stop_step is not None:
                    actual += ["--stop-after-updates", stop_step]
                artifacts = [run / "initial.pt"]
                if stop_step is None:
                    artifacts += [
                        run / "summary.json",
                        run / "checkpoints/samples_0100000.pt",
                        run / "dev_step_012500.json",
                    ]
                supervisor.execute(Stage(f"{name}_{stage}", actual, artifacts, str(run / "training.jsonl")))
            reference = ROOT / "artifacts/window_spectral/runs/staged_100k_seed42/primary"
            save_json(output / f"{name}_completion_audit.json", inspect_completed_run(run, reference))
        supervisor.state.update(status="complete", stage="complete", finished_at=now())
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
