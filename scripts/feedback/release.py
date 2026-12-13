"""Collect only numerical answers, diagnostics and public training metadata for release."""

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "artifacts/feedback"
TARGET = ROOT / "results/feedback"
CODE = ROOT / "experiments/feedback"


def write(rel, raw, *, destination=None):
    assert not any(
        pattern in raw
        for pattern in [
            b"/root/",
            b"/dev/shm/",
            b"/mnt/data/",
            b"github_pat_",
            b"ghp_",
            b"Bearer ",
            b"PRIVATE KEY-----",
        ]
    )
    path = (TARGET if destination is None else destination) / rel
    if path.suffix == ".csv":
        raw = raw.replace(b"\r\n", b"\n")
        fields = set(raw.splitlines()[0].decode().strip().split(","))
        assert not fields.intersection(
            {"question", "image", "image_path", "prediction", "raw_prediction", "answer", "target", "pixels"}
        )
    assert path.suffix in (".json", ".csv", ".jsonl")
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        assert path.read_bytes() == raw, rel
    else:
        path.write_bytes(raw)


def copy(rel, as_path=None):
    write(as_path or rel, (SRC / rel).read_bytes())


def save(rel, data):
    write(rel, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def release(*, primary_only=False):
    checks = {}
    for name, snapshot in [
        ("protocol", "protocol_before_training"),
        ("diagnostics", "diagnostics_before_dev"),
        ("replication", "replication_before_results"),
        ("spatial_plan", "spatial_plan_before_dev"),
        ("scale_plan", "scale_plan_before_selection"),
        ("robustness", "robustness_before_reserves"),
        ("readout_plan", "readout_plan_before_reserves"),
        ("exit_plan", "exit_plan_before_reserves"),
        ("entry_plan", "entry_plan_before_reserves"),
        ("transport_plan", "transport_before_results"),
    ]:
        raw = (CODE / (name + ".md")).read_bytes()
        assert (SRC / (snapshot + ".md")).read_bytes() == raw, name
        checks[name + ".md"] = hashlib.sha256(raw).hexdigest()
    save("checks/plans.json", checks)
    copy("data/selection.json", "selection.json")
    copy("input_sizes.csv", "checks/input_sizes.csv")
    copy("topics.csv")
    copy("by_type.csv")
    copy("independent_selection.json", "independent/selection.json")
    for k in [
        "preflight",
        "benchmark",
        "resume_test",
        "trajectory_400",
        "smoke_train",
        "fine_inputs",
        "final_inputs",
        "independent_inputs",
        "inference_inputs",
        "portable_checks",
    ]:
        copy(k + ".json", "checks/" + k + ".json")
    copy("replay_pilot/benchmark.json", "checks/pilot_benchmark.json")
    runs = ["run", "seed43/run"]
    if not primary_only:
        copy("suite_checks.json", "checks/suite_checks.json")
        copy("suite/controls.json", "checks/control_adapter.json")
        runs.append("entry/run")
    for run in runs:
        copy(run + "/identity.json")
        copy(run + "/updates.jsonl")
        for path in (SRC / run).glob("session_*.json"):
            copy(path.relative_to(SRC))
    records = list(map(json.loads, (SRC / "run/updates.jsonl").read_text().splitlines()))
    old = list(map(json.loads, (SRC / "replay_pilot/run/updates.jsonl").read_text().splitlines()[:50]))
    for i, r in enumerate(old):
        assert {k: v for k, v in r.items() if k not in ("seconds", "peak_gib")} == {
            k: v for k, v in records[i].items() if k not in ("seconds", "peak_gib")
        }
    summary = {
        "examples": records[-1]["seen"],
        "updates": records[-1]["step"],
        "update_seconds": sum(r["seconds"] for r in records),
        "peak_reserved_gib": max(r["peak_gib"] for r in records),
        "warm_steps": [26, 50],
        "pilot_seconds": statistics.mean(r["seconds"] for r in old[25:]),
        "current_seconds": statistics.mean(r["seconds"] for r in records[25:50]),
    }
    write("checks/pilot_400.jsonl", ("\n".join(json.dumps(r) for r in old) + "\n").encode())
    device = []
    for trace in sorted((SRC / "telemetry").glob("*.csv")):
        copy(trace.relative_to(SRC))
        with trace.open() as f:
            device.extend(csv.DictReader(f))
    summary.update(telemetry_records=len(device), device_peak_mib=max(int(r["used_mib"]) for r in device))
    save("run/training_summary.json", summary)
    for stage in [
        "dev2k",
        "dev",
        "heldout",
        "independent",
        "seed43/dev",
        "seed43/heldout",
        "seed43/independent",
    ]:
        for f in ["summary.json", "answers.csv", "losses.csv"]:
            copy(stage + "/" + f)
    for study in ["views", "scales"]:
        stage = study + "_dev"
        for f in ["summary.json", "answers.csv", "screen.csv"]:
            copy(stage + "/" + f)
        if json.loads((SRC / stage / "summary.json").read_text())["improves_both"]:
            for f in ["summary.json", "answers.csv"]:
                copy(study + "_heldout/" + f)
    for f in ["summary.json", "timings.csv"]:
        copy("cost/" + f)
    for f in ["summary.json", "changes.csv", "spatial.csv", "maps.json"]:
        copy("diagnostics/" + f)
    for f in ["summary.json", "ranking.csv", "fit.csv"]:
        copy("readout/" + f)
    copy("seed43/run/interruption.json")
    copy("seed43/run/overlap_original.jsonl")
    if not primary_only:
        for f in ("summary.json", "spatial.csv", "answers.csv"):
            copy("transport/" + f)
        copy("entry/evaluation.json")
        for sub in ("dev", "heldout", "independent"):
            for f in ("summary.json", "answers.csv"):
                copy("entry/" + sub + "/" + f)
    for f in ["summary.json", "answers.csv", "spatial.csv"]:
        copy("exit_dev/" + f)
    if json.loads((SRC / "exit_dev/summary.json").read_text())["qualifies"]:
        for f in ["summary.json", "answers.csv"]:
            copy("exit_heldout/" + f)
    print("Released numerical files", len(list(TARGET.rglob("*.*"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--primary-only", action="store_true", help="Exclude Entry and the held-sublayer follow-up"
    )
    release(primary_only=parser.parse_args().primary_only)
