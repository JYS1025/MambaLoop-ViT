"""Audit the public numerical tables using only the Python standard library."""

import csv
import json
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read_csv(path):
    with (RESULTS / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return math.isclose(float(a), float(b), abs_tol=1e-10)


def verify_training():
    splits = {}
    for name, size in (("dev", 1000), ("testdev", 2000), ("train_10000", 10000), ("train_100000", 100000)):
        records = read_csv(f"splits/{name}.csv")
        splits[name] = {r["question_id"]: r["image_id"] for r in records}
        check(len(records) == len(splits[name]) == size, name)
    for left, right in (
        ("dev", "testdev"),
        ("train_10000", "dev"),
        ("train_10000", "testdev"),
        ("train_100000", "dev"),
        ("train_100000", "testdev"),
    ):
        a, b = splits[left], splits[right]
        check(
            a.keys().isdisjoint(b) and set(a.values()).isdisjoint(b.values()), f"Overlapping {left}/{right}"
        )
    for group, size in (("pilot", 10000), ("attention", 100000), ("pissa", 100000)):
        order = [r["question_id"] for r in read_csv(f"splits/order_{group}.csv")]
        check(len(order) == size and set(order) == splits[f"train_{size}"].keys(), f"{group} order")
    total = 0
    init = {}
    runs = read_csv("runs.csv")
    for run in runs:
        name = run["run"]
        group = name.split("_")[0]
        check(init.setdefault(group, run["initial_lora_sha256"]) == run["initial_lora_sha256"], name)
        steps = read_csv(f"training/{name}.csv")
        check(len(steps) == int(run["updates"]) == int(run["samples_seen"]) // 8, name)
        for index, item in enumerate(steps, 1):
            check(int(item["step"]) == index and int(item["samples_seen"]) == index * 8, name)
            check(all(math.isfinite(float(v)) and float(v) >= 0 for v in item.values()), name)
        check(close(math.fsum(float(r["seconds"]) for r in steps), run["sum_update_seconds"]), name)
        total += len(steps)
    check(len(runs) == 11 and total == 81250, "Missing runs or updates")
    print(f"Verified {len(runs)} training runs and {total:,} updates.")
    return splits


def verify_accuracy(splits):
    acc = {}
    for split in ("dev", "testdev"):
        rows = read_csv(f"correct_{split}.csv")
        check(len(rows) == len(splits[split]), split)
        check({r["question_id"]: r["image_id"] for r in rows} == splits[split], split)
        for col in rows[0].keys() - {"question_id", "image_id"}:
            checks = [int(r[col]) for r in rows]
            check(set(checks) <= {0, 1}, col)
            acc[split, col] = sum(checks) / len(checks)
    metrics = read_csv("evaluations.csv")
    keys = set()
    for item in metrics:
        split = item["split"]
        key = (split, item["run"] + "_" + item["samples_seen"])
        check(close(acc[key], item["accuracy"]), key)
        check(int(item["questions"]) == len(splits[split]), key)
        check(int(item["images"]) == len(set(splits[split].values())), key)
        check(math.isfinite(float(item["answer_nll"])), key)
        keys.add(key)
    check(len(metrics) == len(keys) == 48 and keys == acc.keys(), "Evaluation coverage")
    pairs = read_csv("paired.csv")
    for row in pairs:
        split = row["split"]
        delta = acc[split, row["a"]] - acc[split, row["b"]]
        check(close(100 * delta, row["difference_pp"]), row)
    print(f"Recomputed {len(metrics)} accuracies and {len(pairs)} paired differences.")


def verify_gate():
    summary = json.loads((RESULTS / "gate_k2/summary.json").read_text())
    rows = read_csv("gate_k2/interventions.csv")
    normal = {r["question_id"]: r["pissa_gru_k2_100000"] for r in read_csv("correct_dev.csv")}
    check(
        len(rows) == len(normal) and {r["question_id"]: r["normal_correct"] for r in rows} == normal,
        "Gate study and terminal GRU scores differ",
    )
    subset = [r for r in rows if r["fixed_correct"] != ""]
    check(len(subset) == summary["subset_questions"], "Gate subset coverage")
    check(all(bool(r["fixed_correct"]) == bool(r["open_correct"]) for r in rows), "Mismatched subset IDs")
    for col, stat, group in (
        ("normal_correct", "normal_accuracy", rows),
        ("bypass_correct", "same_checkpoint_bypass_accuracy", rows),
        ("bypass_agrees", "prediction_agreement", rows),
        ("normal_correct", "subset_normal_accuracy", subset),
        ("fixed_correct", "subset_fixed_initial_gate_accuracy", subset),
        ("open_correct", "subset_open_gate_accuracy", subset),
        ("fixed_agrees", "subset_fixed_gate_prediction_agreement", subset),
    ):
        check(close(sum(int(r[col]) for r in group) / len(group), summary[stat]), stat)
    images = read_csv("gate_k2/per_image.csv")
    check(len(images) == len({r["image_id"] for r in images}) == summary["unique_images"], "Image count")
    for row in images:
        check(
            0 <= float(row["gate_min"]) <= float(row["gate_mean"]) <= float(row["gate_max"]) <= 1,
            row["image_id"],
        )
    print(f"Verified GRU interventions on {len(rows)} questions and gate ranges on {len(images)} images.")


if __name__ == "__main__":
    verify_accuracy(verify_training())
    verify_gate()
