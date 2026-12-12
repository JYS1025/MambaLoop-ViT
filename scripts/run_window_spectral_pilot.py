#!/usr/bin/env python3
"""Bounded 10K PiSSA pilot, followed by its matched K1 control."""

import argparse
import json
import math
import os
import signal
import tarfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

from run_gqa_overnight import ROOT, Stage, Supervisor, digest, now, read_json, save_json

CONFIGS = {
    "primary": ROOT / "experiments/window_spectral/configs/primary_12_19_k2_pissa.json",
    "k1": ROOT / "experiments/window_spectral/configs/k1_pissa.json",
}


def verify_pair(primary, control):
    expected = {**primary, "loop": {**primary["loop"], "loops": 1}}
    if control != expected:
        raise ValueError("K1 must match the primary in every setting except loop count")
    if primary["loop"] != {"start": 12, "stop": 20, "loops": 2}:
        raise ValueError("Expected blocks12–19/K2")
    base, adapter = primary["training"], primary["adapter"]
    if primary["train_limit"] != 10000 or base["epochs"] != 1 or base["gradient_accumulation"] != 8:
        raise ValueError("Expected one10K epoch with effective batch8")
    if adapter["initialization"] != "pissa" or adapter["scope"] != "all_attention_mlp":
        raise ValueError("Expected full-vision PiSSA")


def preserve_initial(output):
    source, target = Path(output) / "checkpoints/step_000000.pt", Path(output) / "initial.pt"
    if source.exists() and not target.exists():
        # The trainer atomically publishes a complete checkpoint. Keep its inode
        # when rolling step files are pruned; do not copy a partially written file.
        try:
            os.link(source, target)
        except FileExistsError:
            pass


def completed_run(output):
    summary = read_json(Path(output) / "summary.json")
    state = summary["state"]
    if state["status"] != "complete" or state["step"] != 1250 or state["samples_seen"] != 10000:
        raise ValueError(f"Incomplete10K run: {output}")
    if summary["trainable_parameters"] != 3145728:
        raise ValueError("Wrong trainable parameter count")
    rows = [json.loads(line) for line in (Path(output) / "training.jsonl").read_text().splitlines()]
    if len(rows) != 1250 or [r["step"] for r in rows] != list(range(1, 1251)):
        raise ValueError("Incomplete optimizer trace")
    if any(not math.isfinite(r[k]) for r in rows for k in ["answer_nll", "gradient_norm_before_clip"]):
        raise ValueError("Nonfinite training trace")
    if len({qid for r in rows for qid in r["sample_ids"]}) != 10000:
        raise ValueError("Training did not consume10000 distinct questions")
    return summary, rows


def comparison(output):
    from looped_vision.evaluation import paired_image_bootstrap
    from looped_vision.gqa_data import read_manifest
    from looped_vision.trainer import read_checkpoint

    results, traces, identities = {}, {}, {}
    for name in CONFIGS:
        run = output / name
        summary, traces[name] = completed_run(run)
        identities[name] = read_json(run / "experiment.json")
        checkpoints = [read_json(p) for p in sorted(run.glob("dev_step_*.json"))]
        if [p["state"]["samples_seen"] for p in checkpoints] != [5000, 10000]:
            raise ValueError("Missing predetermined dev milestones")
        best = max(checkpoints, key=lambda p: p["metrics"]["accuracy"])
        saved = read_checkpoint(run / "checkpoints/best.pt")
        if saved["state"]["step"] != best["state"]["step"]:
            raise ValueError("Best checkpoint differs from the recorded dev selection")
        initial = read_json(run / "initial_dev.json")
        results[name] = {
            "summary": summary,
            "initial_dev": initial["metrics"],
            "best_dev": best["metrics"],
            "best_step": best["state"]["step"],
            "last_dev": checkpoints[-1]["metrics"],
            "predictions": best["predictions"],
        }
    a, b = identities["primary"], identities["k1"]
    verify_pair(a["config"], b["config"])
    if a["splits"] != b["splits"]:
        raise ValueError("Training/development splits differ between conditions")
    if a["model"]["initial_trainable_sha256"] != b["model"]["initial_trainable_sha256"]:
        raise ValueError("Initial adapters differ")
    for field in ["sample_ids", "learning_rates"]:
        if [r[field] for r in traces["primary"]] != [r[field] for r in traces["k1"]]:
            raise ValueError(f"Matched training field differs: {field}")
    records = read_manifest(a["config"]["training"]["dev_manifest"], role="dev")
    paired = paired_image_bootstrap(records, results["primary"]["predictions"], results["k1"]["predictions"])
    for row in results.values():
        row.pop("predictions")
    return {
        "conditions": results,
        "best_dev_accuracy_difference_pp": 100 * paired["difference_a_minus_b"],
        "paired_image_bootstrap": paired,
        "matching_checks": {
            "same_splits": True,
            "same_initial_adapters": True,
            "same_sample_order": True,
            "same_lr_schedule": True,
        },
        "interpretation": "Development comparison after checkpoint selection; one seed, not a fresh final test.",
    }


def main():
    from experiments.window_spectral.config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/window_spectral/runs/pilot_10k_seed42"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    status_path = output / "control/status.json"
    if args.status:
        print(json.dumps(read_json(status_path), indent=2))
        return
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError("Existing pilot; inspect --status or explicitly --resume")
    configs = {name: load_config(path) for name, path in CONFIGS.items()}
    verify_pair(configs["primary"], configs["k1"])
    supervisor = Supervisor(output, poll=10, stage_hours=10, max_hours=24)
    # Children acquire the common GPU lock themselves. The supervisor holds a
    # separate queue lock, avoiding a nested acquisition of the same GPU lock.
    supervisor.acquire(ROOT / "artifacts/locks/window_spectral_10k_seed42.queue.lock")
    protocol_path = supervisor.control / "protocol.json"
    if args.resume:
        protocol, previous = read_json(protocol_path), read_json(status_path)
        if previous["status"] == "complete":
            print(json.dumps(previous, indent=2))
            return
        supervisor.state["completed_stages"] = previous["completed_stages"]
        supervisor.max_seconds = (
            datetime.fromisoformat(protocol["deadline"]) - datetime.now(UTC)
        ).total_seconds()
        supervisor.bound = protocol["bound_files"]
    else:
        files = [
            *sorted((ROOT / "src/looped_vision").glob("*.py")),
            *sorted((ROOT / "experiments/window_spectral").glob("*.py")),
            *CONFIGS.values(),
            ROOT / "configs/gqa_naive_100k.json",
            ROOT / "scripts/run_window_spectral_pilot.py",
            ROOT / "scripts/run_gqa_overnight.py",
            ROOT / "upstream.lock.json",
            ROOT / "requirements.lock.txt",
            ROOT / "reports/window_spectral/implementation_validation.json",
            Path(configs["primary"]["adapter"]["init_cache"]),
            Path(configs["primary"]["training"]["train_manifest"]),
            Path(configs["primary"]["training"]["dev_manifest"]),
        ]
        supervisor.bound = {str(p): digest(p) for p in files}
        archive = supervisor.control / "source_snapshot.tar.gz"
        with tarfile.open(archive, "w:gz") as stream:
            for path in files:
                if path.suffix in {".py", ".json", ".txt"} and "artifacts" not in path.parts:
                    stream.add(path, arcname=str(path.relative_to(ROOT)))
        protocol = {
            "created_at": now(),
            "configs": configs,
            "order": list(CONFIGS),
            "train_examples_per_condition": 10000,
            "updates_per_condition": 1250,
            "dev_examples": 1000,
            "dev_milestones": [5000, 10000],
            "initial_evaluation": "Preserve step0; evaluate on dev after training each condition",
            "final_test_policy": "No final/test evaluation or automatic100K expansion",
            "failure_policy": "Stop queue on failed child, changed inputs, OOM/nonfinite loss; no blind retries",
            "source_snapshot_sha256": digest(archive),
            "bound_files": supervisor.bound,
            "deadline": (datetime.now(UTC) + timedelta(hours=24)).isoformat(),
        }
        save_json(protocol_path, protocol)
    original_guard = supervisor.guard

    def guard():
        original_guard()
        for name in CONFIGS:
            preserve_initial(output / name)

    supervisor.guard = guard
    supervisor.state.update(protocol=str(protocol_path), planned_order=list(CONFIGS))

    def stop(_number, _frame):
        raise KeyboardInterrupt("Pilot stop requested")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    python = ROOT / ".venv/bin/python"
    try:
        for name, config in CONFIGS.items():
            run = output / name
            supervisor.state["condition"] = name
            command = [
                python,
                "-m",
                "experiments.window_spectral.cli",
                "train",
                "--config",
                config,
                "--output",
                run,
            ]
            if args.resume and (run / "checkpoints/latest.pt").exists():
                command += ["--resume", run / "checkpoints/latest.pt"]
            supervisor.execute(
                Stage(
                    f"{name}_train",
                    command,
                    [run / "summary.json", run / "checkpoints/best.pt", run / "initial.pt"],
                    str(run / "training.jsonl"),
                )
            )
            completed_run(run)
            supervisor.execute(
                Stage(
                    f"{name}_initial_dev",
                    [
                        python,
                        "-m",
                        "experiments.window_spectral.cli",
                        "evaluate",
                        "--checkpoint",
                        run / "initial.pt",
                        "--manifest",
                        configs[name]["training"]["dev_manifest"],
                        "--role",
                        "dev",
                        "--output",
                        run / "initial_dev.json",
                    ],
                    [run / "initial_dev.json"],
                )
            )
        save_json(output / "comparison.json", comparison(output))
        supervisor.state.update(
            status="complete", stage="complete", finished_at=now(), comparison=str(output / "comparison.json")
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
