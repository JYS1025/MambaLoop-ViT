#!/usr/bin/env python3
"""100K-horizon matched experiments, pausing after10K for an explicit review."""

import argparse
import json
import math
import signal
import tarfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

from run_gqa_overnight import ROOT, Stage, Supervisor, digest, now, read_json, save_json
from run_window_spectral_pilot import preserve_initial

CONFIGS = {
    "primary": ROOT / "experiments/window_spectral/configs_100k/primary_100k.json",
    "k1": ROOT / "experiments/window_spectral/configs_100k/k1_100k.json",
}


def verify_pair(primary, control):
    if control != {**primary, "loop": {**primary["loop"], "loops": 1}}:
        raise ValueError("K1 must match K2 in every setting except loop count")
    base = primary["training"]
    if primary["train_limit"] != 100000 or base["epochs"] != 1 or base["gradient_accumulation"] != 8:
        raise ValueError("Expected one100K epoch, effective batch8")
    if primary["loop"] != {"start": 12, "stop": 20, "loops": 2}:
        raise ValueError("Expected blocks12–19/K2")
    if primary["adapter"]["initialization"] != "pissa" or primary["adapter"]["scope"] != "all_attention_mlp":
        raise ValueError("Expected full-vision PiSSA")
    if base["dev_accuracy_samples_seen"] != [5000, 10000, 30000, 50000, 100000]:
        raise ValueError("Unexpected development milestones")


def checkpoint_at(run, samples):
    return Path(run) / f"checkpoints/samples_{samples:07d}.pt"


def phase_artifacts(run, samples):
    return [
        checkpoint_at(run, samples),
        Path(run) / f"dev_step_{samples // 8:06d}.json",
        Path(run) / "initial.pt",
    ]


def inspect_phase(run, samples):
    from looped_vision.trainer import read_checkpoint

    saved = read_checkpoint(checkpoint_at(run, samples))
    state = saved["state"]
    if state["step"] != samples // 8 or state["samples_seen"] != samples:
        raise ValueError("Checkpoint does not match the requested review boundary")
    expected_cursor = samples if samples < 100000 else 0
    if state["next_sample"] != expected_cursor or state["epoch"] != int(samples == 100000):
        raise ValueError("Wrong100K dataset cursor/epoch")
    identity = saved["identity"]
    if identity["config"]["train_limit"] != 100000 or identity["model"]["trainable_parameters"] != 3145728:
        raise ValueError("Wrong horizon or adapter scope")
    rows = [json.loads(line) for line in (Path(run) / "training.jsonl").read_text().splitlines()]
    prefix = rows[: samples // 8]
    if len(prefix) != samples // 8 or [r["step"] for r in prefix] != list(range(1, samples // 8 + 1)):
        raise ValueError("Incomplete training prefix")
    if any(not math.isfinite(r[k]) for r in prefix for k in ["answer_nll", "gradient_norm_before_clip"]):
        raise ValueError("Nonfinite training trace")
    if len({qid for r in prefix for qid in r["sample_ids"]}) != samples:
        raise ValueError("Training prefix repeated question IDs")
    return identity, prefix


def comparison(output, samples):
    from looped_vision.evaluation import paired_image_bootstrap
    from looped_vision.gqa_data import read_manifest

    identities, traces, conditions, predictions = {}, {}, {}, {}
    for name in CONFIGS:
        run = output / name
        identities[name], traces[name] = inspect_phase(run, samples)
        devs = [read_json(path) for path in sorted(run.glob("dev_step_*.json"))]
        devs = [d for d in devs if d["state"]["samples_seen"] <= samples]
        if not devs or devs[-1]["state"]["samples_seen"] != samples:
            raise ValueError("Missing review-boundary development evaluation")
        best = max(devs, key=lambda d: d["metrics"]["accuracy"])
        conditions[name] = {
            "best_dev": best["metrics"],
            "best_step": best["state"]["step"],
            "last_dev": devs[-1]["metrics"],
            "samples_seen": samples,
            "checkpoint": str(checkpoint_at(run, samples)),
            "last_learning_rate": traces[name][-1]["learning_rates"],
        }
        predictions[name] = best["predictions"]
    primary, control = identities["primary"], identities["k1"]
    verify_pair(primary["config"], control["config"])
    if primary["splits"] != control["splits"]:
        raise ValueError("Different data splits")
    for key in [
        "initial_trainable_sha256",
        "extension_source_sha256",
        "source_sha256",
        "versions",
        "precision",
    ]:
        if primary["model"][key] != control["model"][key]:
            raise ValueError(f"Different initialization/source/environment: {key}")
    for field in ["sample_ids", "learning_rates"]:
        if [r[field] for r in traces["primary"]] != [r[field] for r in traces["k1"]]:
            raise ValueError(f"Unmatched training field: {field}")
    records = read_manifest(primary["config"]["training"]["dev_manifest"], role="dev")
    paired = paired_image_bootstrap(records, predictions["primary"], predictions["k1"])
    return {
        "samples_per_condition": samples,
        "planned_horizon": 100000,
        "conditions": conditions,
        "best_dev_accuracy_difference_pp": 100 * paired["difference_a_minus_b"],
        "paired_image_bootstrap": paired,
        "matching_checks": "Same100K dataset prefix/order, initial adapters, LR schedule, precision and source",
        "continuation_policy": "Continue latest10K checkpoint, including optimizer/scheduler/RNG/cursor; never restart from best5K",
        "interpretation": "One-seed development comparison after checkpoint selection; not a fresh final test.",
    }


def main():
    from experiments.window_spectral.config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/window_spectral/runs/staged_100k_seed42"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--continue-100k", action="store_true", help="Use only after explicit approval of10K results"
    )
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    status_path = output / "control/status.json"
    if args.status:
        print(json.dumps(read_json(status_path), indent=2))
        return
    if args.continue_100k and not args.resume:
        raise ValueError("Continuation requires --resume and existing10K review artifacts")
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError("Existing staged experiment; explicitly resume")
    configs = {name: load_config(path) for name, path in CONFIGS.items()}
    verify_pair(configs["primary"], configs["k1"])
    if args.continue_100k and not (output / "comparison_10k.json").is_file():
        raise ValueError("Review results must exist before100K continuation")
    supervisor = Supervisor(output, poll=10, stage_hours=45, max_hours=96)
    supervisor.acquire(ROOT / "artifacts/locks/window_spectral_staged_seed42.queue.lock")
    protocol_path = supervisor.control / "protocol.json"
    if args.resume:
        protocol, previous = read_json(protocol_path), read_json(status_path)
        if previous["status"] == "complete":
            print(json.dumps(previous, indent=2))
            return
        supervisor.state["completed_stages"] = previous["completed_stages"]
        supervisor.bound = protocol["bound_files"]
        # The time spent waiting for the user at10K is outside the compute budget.
        if args.continue_100k and previous["status"] == "awaiting_review":
            approval = {
                "approved_at": now(),
                "method": "Explicit --continue-100k after user review",
                "review_sha256": digest(output / "comparison_10k.json"),
                "deadline": (datetime.now(UTC) + timedelta(hours=96)).isoformat(),
            }
            save_json(supervisor.control / "continuation_approval.json", approval)
        approval_path = supervisor.control / "continuation_approval.json"
        if args.continue_100k and approval_path.exists():
            approval = read_json(approval_path)
            supervisor.max_seconds = (
                datetime.fromisoformat(approval["deadline"]) - datetime.now(UTC)
            ).total_seconds()
            supervisor.bound[str(output / "comparison_10k.json")] = approval["review_sha256"]
        else:
            supervisor.max_seconds = (
                datetime.fromisoformat(protocol["deadline"]) - datetime.now(UTC)
            ).total_seconds()
    else:
        files = [
            *sorted((ROOT / "src/looped_vision").glob("*.py")),
            *sorted((ROOT / "experiments/window_spectral").glob("*.py")),
            *CONFIGS.values(),
            ROOT / "configs/gqa_naive_100k.json",
            ROOT / "scripts/run_window_spectral_staged.py",
            ROOT / "scripts/run_window_spectral_pilot.py",
            ROOT / "scripts/run_gqa_overnight.py",
            ROOT / "requirements.lock.txt",
            ROOT / "upstream.lock.json",
            Path(configs["primary"]["adapter"]["init_cache"]),
            Path(configs["primary"]["training"]["train_manifest"]),
            Path(configs["primary"]["training"]["dev_manifest"]),
        ]
        supervisor.bound = {str(path): digest(path) for path in files}
        snapshot = supervisor.control / "source_snapshot.tar.gz"
        with tarfile.open(snapshot, "w:gz") as archive:
            for path in files:
                if path.suffix in {".py", ".json", ".txt"} and "artifacts" not in path.parts:
                    archive.add(path, arcname=str(path.relative_to(ROOT)))
        protocol = {
            "created_at": now(),
            "configs": configs,
            "horizon_samples": 100000,
            "horizon_updates": 12500,
            "review_samples": 10000,
            "review_updates": 1250,
            "warmup_updates": 375,
            "first_phase_order": list(CONFIGS),
            "decision_policy": "Stop after both10K evaluations; no automatic90K extension",
            "continuation_policy": "Exact resume of the same100K experiment from latest10K checkpoint",
            "failure_policy": "Stop on failed child, changed inputs, OOM/nonfinite values; no blind retries",
            "final_policy": "Development evaluations only; no final/test evaluation automatically",
            "source_snapshot_sha256": digest(snapshot),
            "bound_files": supervisor.bound,
            "deadline": (datetime.now(UTC) + timedelta(hours=96)).isoformat(),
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
        horizon_samples=100000,
        review_samples=10000,
        continuation_authorized=args.continue_100k,
    )

    def stop(_number, _frame):
        raise KeyboardInterrupt("Staged experiment stop requested")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    python = ROOT / ".venv/bin/python"
    try:
        limits = [10000, 100000] if args.continue_100k else [10000]
        for samples in limits:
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
                    "--stop-after-updates",
                    samples // 8,
                ]
                if (run / "checkpoints/latest.pt").exists():
                    command += ["--resume", run / "checkpoints/latest.pt"]
                supervisor.execute(
                    Stage(
                        f"{name}_to_{samples}",
                        command,
                        phase_artifacts(run, samples),
                        str(run / "training.jsonl"),
                    )
                )
                inspect_phase(run, samples)
            result_path = output / f"comparison_{samples // 1000}k.json"
            save_json(result_path, comparison(output, samples))
        if args.continue_100k:
            supervisor.state.update(status="complete", stage="complete", finished_at=now())
        else:
            supervisor.state.update(
                status="awaiting_review",
                stage="review_10k",
                finished_at=now(),
                comparison=str(output / "comparison_10k.json"),
                gpu_released=True,
                message="Both10K prefixes complete; explicit user decision required before90K continuation",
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
