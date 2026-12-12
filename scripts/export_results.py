"""Rebuild the numerical release from completed local runs, without running the model."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from looped_vision.evaluation import paired_image_bootstrap, score_predictions

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "artifacts/runs"
PILOT = RUNS / "gqa_pilot_seed42"
SPECTRAL = ROOT / "artifacts/window_spectral/runs/staged_100k_seed42"
GRU = ROOT / "artifacts/gru_gating/runs/100k_seed42"
PROBE = ROOT / "reports/gru_gating/gate_collapse_100k"
TRAINED = {
    **{f"pilot_P{i}": PILOT / f"P{i}" for i in range(5)},
    "attention_k1": RUNS / "gqa_k1_100k_seed42/P0",
    "attention_naive_k3": RUNS / "gqa_naive_100k_seed42/P1",
    "pissa_k1": SPECTRAL / "k1",
    "pissa_naive_k2": SPECTRAL / "primary",
    "pissa_gru_k2": GRU / "k2",
    "pissa_gru_k3": GRU / "k3",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_csv(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def split_ids(records):
    return [{"question_id": r["id"], "image_id": r["image_id"]} for r in records]


def export_splits(out):
    base = ROOT / "artifacts/gqa_100k"
    pilot = ROOT / "artifacts/gqa_pilot"
    result = {}
    for source, name, size in (("dev", "dev", 1000), ("final", "testdev", 2000)):
        result[name] = list(rows(base / f"{source}.jsonl"))
        other = list(rows(pilot / f"{source}.jsonl"))
        fields = ("id", "image_id", "image_sha256", "question", "answer", "types")
        require(len(other) == size, name)
        require(all(a[k] == b[k] for a, b in zip(result[name], other, strict=True) for k in fields), name)
        write_csv(out / "splits" / f"{name}.csv", split_ids(result[name]))
    held_out = {r["image_sha256"] for records in result.values() for r in records}
    require(len(held_out) == 930 + 386, "Unexpected held-out image count")
    trains = {}
    for path, size in ((pilot, 10000), (base, 100000)):
        ids = {}
        for record in rows(path / "train.jsonl"):
            require(record["image_sha256"] not in held_out, "Train/evaluation image overlap")
            require(record["id"] not in ids, "Duplicate train question")
            ids[record["id"]] = record["image_id"]
        require(len(ids) == size, "Wrong training set size")
        trains[size] = ids
        write_csv(
            out / "splits" / f"train_{size}.csv", [{"question_id": q, "image_id": i} for q, i in ids.items()]
        )
    selection = read(base / "selection.json")
    write_json(
        out / "splits/sources.json",
        {
            "seed": selection["seed"],
            "source_sha256": {k: v["sha256"] for k, v in selection["sources"].items()},
            "train_question_overlap": len(trains[10000].keys() & trains[100000].keys()),
        },
    )
    return result, trains


def export_training(out, name, path, ids, orders):
    summary = read(path / "summary.json")
    state = summary["state"]
    require(state["status"] == "complete" and state["samples_seen"] == len(ids), name)
    experiment = read(path / "experiment.json")
    model = experiment["model"]
    config = experiment["config"].get("training", experiment["config"])
    require(config["seed"] == 42 and config["gradient_accumulation"] == 8, name)
    data, order = [], []
    for step, item in enumerate(rows(path / "training.jsonl"), 1):
        order.extend(item["sample_ids"])
        require(item["step"] == step and item["samples_seen"] == len(order) == step * 8, name)
        row = {
            key: item[key]
            for key in ("step", "samples_seen", "answer_nll", "gradient_norm_before_clip", "seconds")
        }
        row.update({f"lr_group_{i}": rate for i, rate in enumerate(item["learning_rates"])})
        require(all(math.isfinite(x) and x >= 0 for x in row.values()), name)
        data.append(row)
    require(len(data) == state["step"] and len(order) == len(ids) and set(order) == ids.keys(), name)
    group = name.split("_")[0]
    require(orders.setdefault(group, order) == order, f"Training order changed within {group}")
    write_csv(out / "training" / f"{name}.csv", data)
    return {
        "run": name,
        "samples_seen": len(order),
        "updates": len(data),
        "trainable_parameters": summary["trainable_parameters"],
        "peak_allocated_gib": summary["memory"]["peak_allocated_gib"],
        "peak_reserved_gib": summary["memory"]["peak_reserved_gib"],
        "sum_update_seconds": math.fsum(r["seconds"] for r in data),
        "initial_lora_sha256": model.get("initial_lora_sha256", model["initial_trainable_sha256"]),
        "initial_gate_sha256": model.get("initial_gate_sha256") or "",
        "training_log_sha256": hashlib.sha256((path / "training.jsonl").read_bytes()).hexdigest(),
    }


def evaluate_saved(records, entry):
    metrics = entry["metrics"]
    pred = entry["predictions"]
    computed = score_predictions(records, pred)
    for field in ("questions", "images", "accuracy", "by_type"):
        require(metrics[field] == computed[field], f"Stored {field} disagrees with prediction rescore")
    return {p["questionId"]: p["prediction"] for p in pred}


def export_evaluations(out, records):
    metrics, by_type, losses = [], [], []
    correct = {key: split_ids(group) for key, group in records.items()}
    predictions = {}

    def collect(name, split, samples, path):
        entry = read(path)
        group = records[split]
        answers = evaluate_saved(group, entry)
        key = f"{name}_{samples}"
        fields = {"run": name, "split": split, "samples_seen": samples}
        stats = entry["metrics"]
        metrics.append({**fields, **{k: stats[k] for k in ("questions", "images", "accuracy", "answer_nll")}})
        for category, labels in stats["by_type"].items():
            for label, result in sorted(labels.items()):
                by_type.append({**fields, "category": category, "label": label, **result})
        for item, r in zip(correct[split], group, strict=True):
            item[key] = int(answers[r["id"]] == r["answer"])
        predictions[split, key] = entry["predictions"]

    for name, path in TRAINED.items():
        for p in sorted(path.glob("dev_step_*.json")):
            collect(name, "dev", read(p)["state"]["samples_seen"], p)
        for p in sorted(path.glob("dev_loss_step_*.json")):
            data = read(p)
            losses.append(
                {
                    "run": name,
                    "samples_seen": data["state"]["samples_seen"],
                    "questions": data["metrics"]["questions"],
                    "answer_nll": data["metrics"]["answer_nll"],
                }
            )
        if name.startswith("pilot_"):
            collect(name, "testdev", 10000, PILOT / "evaluations" / path.name / "final.json")
        if name.startswith("attention_"):
            collect(name, "testdev", 100000, path.parent / "final.json")
    for i in range(4):
        for split, filename in (("dev", "dev.json"), ("testdev", "final.json")):
            collect(f"pilot_F{i}", split, 0, PILOT / f"evaluations/F{i}" / filename)
    write_csv(out / "evaluations.csv", metrics)
    write_csv(out / "by_type.csv", by_type)
    write_csv(out / "dev_loss_256.csv", losses)
    for key, data in correct.items():
        write_csv(out / f"correct_{key}.csv", data)
    return predictions


def export_pairs(out, records, predictions):
    comparisons = []
    for split, a, b in (
        ("dev", "pissa_naive_k2_100000", "pissa_k1_100000"),
        ("dev", "pissa_gru_k2_100000", "pissa_k1_100000"),
        ("dev", "pissa_gru_k2_100000", "pissa_naive_k2_100000"),
        ("dev", "pissa_gru_k3_100000", "pissa_k1_100000"),
        ("dev", "pissa_gru_k3_100000", "pissa_gru_k2_100000"),
        ("testdev", "attention_k1_100000", "attention_naive_k3_100000"),
        *(("testdev", "pilot_P4_10000", f"pilot_P{i}_10000") for i in range(4)),
    ):
        x, y = predictions[split, a], predictions[split, b]
        result = paired_image_bootstrap(records[split], x, y, repeats=2000, seed=42)
        first, second = ({r["questionId"]: r["prediction"] for r in items} for items in (x, y))
        comparisons.append(
            {
                "split": split,
                "a": a,
                "b": b,
                "difference_pp": result["difference_a_minus_b"] * 100,
                "low95_pp": result["ci95"][0] * 100,
                "high95_pp": result["ci95"][1] * 100,
                "equal_predictions": sum(first[q] == second[q] for q in first),
                "questions": len(first),
                "images": result["images"],
            }
        )
    write_csv(out / "paired.csv", comparisons)


def compact_probe(report):
    vision = report["vision"]
    gate = vision["trained_gate"]
    bypass = report["bypass_full_dev"]
    cmp = bypass["comparison"]
    paired = cmp["paired_image_bootstrap"]
    subset = report["fixed_gate_subset"]
    fixed = subset["conditions"]["fixed_initial_sigmoid_minus2"]
    return {
        "normal_accuracy": report["original_metrics"]["accuracy"],
        "same_checkpoint_bypass_accuracy": bypass["metrics"]["accuracy"],
        "normal_nll": report["original_metrics"]["answer_nll"],
        "bypass_nll": bypass["metrics"]["answer_nll"],
        "prediction_agreement": cmp["same_answer"] / cmp["questions"],
        "prediction_changes": cmp["different_answer"],
        "normal_only_correct": cmp["normal_only_correct"],
        "bypass_only_correct": cmp["counter_only_correct"],
        "accuracy_difference_pp": 100 * paired["difference_a_minus_b"],
        "accuracy_difference_ci95_pp": [100 * x for x in paired["ci95"]],
        "gate_mean": gate["mean"],
        "gate_std": gate["std"],
        "gate_min": gate["quantiles"]["0.0"],
        "gate_max": gate["quantiles"]["1.0"],
        "gate_below_0_01_fraction": gate["fraction_below"]["0.01"],
        "candidate_update_over_hidden_mean": vision["candidate_update_over_hidden"]["mean"],
        "actual_update_over_hidden_mean": vision["actual_update_over_hidden"]["mean"],
        "accepted_fraction_of_candidate_mean": vision["accepted_fraction_of_candidate"]["mean"],
        "merged_feature_relative_l2_mean": vision["merged_feature_relative_l2"]["mean"],
        "identical_bf16_merged_images": vision["images_with_identical_bf16_merged_features"],
        "unique_images": vision["images"],
        "sampled_tokens": gate["count"],
        "subset_questions": subset["normal_metrics"]["questions"],
        "subset_normal_accuracy": subset["normal_metrics"]["accuracy"],
        "subset_fixed_initial_gate_accuracy": fixed["metrics"]["accuracy"],
        "subset_fixed_gate_prediction_agreement": fixed["comparison"]["same_answer"]
        / fixed["comparison"]["questions"],
        "subset_open_gate_accuracy": subset["conditions"]["fully_open_gate"]["metrics"]["accuracy"],
        "parameters_and_checkpoint_unchanged": report["parameters_and_checkpoint_unchanged"],
    }


def export_gate(out, dev, predictions):
    report = read(PROBE / "results.json")
    summary = compact_probe(report)
    require(summary["parameters_and_checkpoint_unchanged"], "Gate probe integrity")
    write_json(out / "summary.json", summary)
    write_json(out / "vision.json", report["vision"])
    per_image = read(PROBE / "per_image.json")
    gate = torch.load(PROBE / "gate_values.pt", map_location="cpu", weights_only=True)
    require(gate["images"] == [r["image_id"] for r in per_image], "Gate image order")
    require(set(gate["images"]) == {r["image_id"] for r in dev}, "Gate image coverage")
    learned = torch.cat(gate["gates"]).numpy()
    initial = torch.cat(gate["initial_gate_on_trained_features"]).numpy()
    offsets = np.cumsum([0] + [len(v) for v in gate["gates"]])
    require(learned.shape == initial.shape == (summary["sampled_tokens"],), "Token count")
    require(abs(learned.mean(dtype=np.float64) - summary["gate_mean"]) < 1e-6, "Gate mean")
    np.savez_compressed(
        out / "token_gates.npz",
        image_ids=np.asarray(gate["images"]),
        offsets=offsets,
        learned=learned,
        initial_on_trained_features=initial,
    )
    write_csv(
        out / "per_image.csv",
        [
            {
                **{
                    k: r[k]
                    for k in (
                        "image_id",
                        "hidden_norm",
                        "candidate_update_norm",
                        "actual_update_norm",
                        "cosine",
                        "gate_mean",
                        "gate_std",
                        "gate_min",
                        "gate_max",
                        "accepted_fraction_of_candidate",
                        "actual_update_over_hidden",
                        "candidate_update_over_hidden",
                    )
                },
                **{f"merger_{k}": v for k, v in r["merged_features"].items()},
            }
            for r in per_image
        ],
    )
    normal = {p["questionId"]: p["prediction"] for p in predictions["dev", "pissa_gru_k2_100000"]}
    values = [
        {
            "question_id": r["id"],
            "image_id": r["image_id"],
            "normal_correct": int(normal[r["id"]] == r["answer"]),
        }
        for r in dev
    ]
    for condition, file in (
        ("bypass", "bypass_full_dev"),
        ("fixed", "fixed_initial_sigmoid_minus2"),
        ("open", "fully_open_gate"),
    ):
        data = read(PROBE / f"{file}.json")
        ids = {p["questionId"] for p in data["predictions"]}
        generated = evaluate_saved([r for r in dev if r["id"] in ids], data)
        for r, line in zip(dev, values, strict=True):
            q = r["id"]
            line[condition + "_correct"] = int(generated[q] == r["answer"]) if q in ids else ""
            line[condition + "_agrees"] = int(generated[q] == normal[q]) if q in ids else ""
    write_csv(out / "interventions.csv", values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory for the exported tables")
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    records, trains = export_splits(out)
    orders = {}
    data = [
        export_training(out, name, path, trains[10000 if name.startswith("pilot_") else 100000], orders)
        for name, path in TRAINED.items()
    ]
    write_csv(out / "runs.csv", data)
    for group, order in orders.items():
        write_csv(out / "splits" / f"order_{group}.csv", [{"question_id": q} for q in order])
    predictions = export_evaluations(out, records)
    export_pairs(out, records, predictions)
    export_gate(out / "gate_k2", records["dev"], predictions)
    print(f"Exported {len(data)} training runs and {len(predictions)} evaluations to {out}")


if __name__ == "__main__":
    main()
