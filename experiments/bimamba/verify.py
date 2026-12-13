"""Reproduce the candidate-gating statistics and verify controls with only NumPy installed."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from experiments.feedback.verify import check_inputs, close, digest, json_hash, require, tables

from .probe_stats import probe_summary
from .statistics import HEADS, INTERVENTIONS, NAMES, location_summary, summarize

HERE = Path(__file__).parent
TYPES = ("mlp", "bimamba")
ARMS = ("direct", "loop")
END = 24000
RESERVE_SHA = "2ba2031dbf78dab3ad9c088883545e15dfd2d458968b3a93f34decb3854e815d"


def read(path):
    return json.loads(path.read_text())


def disjoint(a, b):
    for name in ("image_id", "question_id"):
        if {r[name] for r in a}.intersection(r[name] for r in b):
            raise ValueError("Shared " + name)


def verify_recovery(log, recovery, cursor, batch):
    """Check the original log prefix, independent reproduction and rolled-back updates."""
    lines = log.read_bytes().splitlines(keepends=True)
    start, remainder = divmod(cursor, batch)
    end = start + recovery["recomputed_steps"]
    require(
        cursor == recovery["checkpoint_seen"] and not remainder and 0 < start <= end <= len(lines),
        "Invalid recovery window",
    )
    require(
        hashlib.sha256(b"".join(lines[:start])).hexdigest() == recovery["saved_prefix_log_sha256"],
        "Original log prefix changed",
    )
    for key, segment in [("prefix", lines[:start]), ("recomputed", lines[start:end])]:
        numerical = [
            {k: v for k, v in json.loads(s).items() if k not in {"seconds", "peak_gib"}} for s in segment
        ]
        require(json_hash(numerical) == recovery[key + "_numerical_sha256"], "Recovery trajectory changed")


def training(root, kind, meta, proposal, train_hash):
    file = root / kind
    ident = read(file / "identity.json")
    cfg = ident["config"]
    require(ident["kind"] == kind and ident["stop"] == END, "Changed training schedule")
    require(cfg == proposal["config"] and ident["base"] == proposal["base"], "Changed training inputs")
    require(ident["train_prefix_sha256"] == train_hash, "Training order")
    require(ident["proposal_sha256"] == proposal["initial"], "Starting proposal")
    require(ident["left_sha256"] != ident["right_sha256"], "Tied directional weights")
    require(ident["code"]["feedback"] == proposal["code"], "Different feedback sources")
    for source, sha in ident["code"].items():
        if source == "feedback":
            for filename, code in sha.items():
                require(digest(HERE.parent / "feedback" / filename) == code, "Changed shared code")
        else:
            require(digest(HERE / source) == sha, "Changed experiment code")
    require(
        ident["runtime"]["mamba_deterministic"] and ident["runtime"]["triton_f32_default"] == "ieee",
        "Different kernel precision",
    )
    pre = meta["methods"][kind]
    require(ident == pre["identity"] and pre["zero_exact"], "Different preflight")
    check = pre["scan_checks"]
    require(check["isolated"] and check["repeatable"], "Failed scan validation")
    if kind == "bimamba":
        errors = check["gradient_relative_l2"]
        require("input" in errors and 0 <= max(errors.values()) < 1e-3, "Mamba derivative")
    require(
        all((v > 0 if kind == "bimamba" else v == 0) for v in check["context_gradients"]),
        "Unexpected context dependence",
    )
    for name in ARMS:
        fit = [r[name] for r in pre["fit"]]
        require(len(fit) == 8 and fit[-1]["nll"] < fit[0]["nll"], "No fit")
        require(all(max(r[s + "_grad"] for r in fit) > 0 for s in ("left", "right")), "Detached mixer")
    history = list(map(json.loads, (file / "updates.jsonl").read_text().splitlines()))
    require(len(history) * cfg["batch"] == END, "Incomplete training")
    for i, row in enumerate(history, 1):
        require((row["step"], row["seen"]) == (i, i * cfg["batch"]), "Step cursor")
        require(row["seconds"] > 0 and row["peak_gib"] > 0, "Missing resources")
        if i <= cfg["warmup"]:
            factor = i / cfg["warmup"]
        else:
            t = (i - cfg["warmup"]) / (cfg["examples"] // cfg["batch"] - cfg["warmup"])
            floor = cfg["min_lr_ratio"]
            factor = floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))
        close(float(row["lr"]), cfg["lr"] * factor)
        for arm in ARMS:
            v = row[arm]
            require(np.isfinite(list(v.values())).all(), "Nonfinite update")
            require(
                0 <= v["gate_min"] <= v["gate"] + 1e-6
                and v["gate"] <= v["gate_max"] + 1e-6
                and v["gate_max"] <= 1,
                "Gate outside range",
            )
            require(
                0 <= v["accepted_relative"] <= v["candidate_relative"] + 1e-6
                and v["proposal_rms"] <= 0.2 + 1e-6,
                "Correction outside bounds",
            )
    require(history[0]["direct"]["nll"] == history[0]["loop"]["nll"], "Initial loss mismatch")
    for arm in ARMS:
        zero = history[0][arm]
        require(zero["proposal_rms"] == zero["accepted_relative"] == 0, "No identity at start")
        require(abs(zero["gate"] - 1 / (1 + math.exp(2))) < 1e-6, "Different gate bias")
        for side in ("left", "right"):
            require(max(r[arm][side + "_grad"] for r in history) > 0, "No mixer gradients")
    stop = 0
    for p in sorted(file.glob("session_*.json")):
        audit = read(p)
        require(audit["unchanged"] and audit["start"] == stop < audit["seen"], "Missing run segment")
        if "recovery" in audit:
            verify_recovery(file / "updates.jsonl", audit["recovery"], audit["seen"], cfg["batch"])
        for name, v in proposal["base"].items():
            require(audit[name] == v, "Frozen adapter or runtime changed")
        replay = audit["replay"]
        require(replay["hits"] + replay["misses"] == 2 * (audit["seen"] - stop), "Decoder counts")
        stop = audit["seen"]
    require(stop == END, "Not the fixed stopping point")
    for v in audit["final"].values():
        for key in ("left_sha256", "right_sha256", "head_sha256", "proposal_sha256"):
            require(v[key] != ident[key], "No parameter update")
        require(v["parameters"] == ident["parameters"], "Number of parameters changed")
    return ident, history


def check_cost(root, dev, weights):
    folder = root / "cost"
    timing = read(folder / "summary.json")
    rows = tables(folder / "timings.csv")
    require(timing["audit"]["unchanged"] and timing["heads"] == weights["source"], "Timing mismatch")
    require(len(rows) == len(NAMES) * 64 == timing["questions"] * len(NAMES), "Timing sample")
    expected = [r["question_id"] for r in dev[:64]]
    for k in NAMES:
        chosen = [r for r in rows if r["model"] == k]
        require([r["question_id"] for r in chosen] == expected, "Timing order")
        for a, b in zip(chosen, dev[:64], strict=True):
            require(a["answer_tokens"] == b[k + "_tokens"], "Different answer length")
            require(int(a["blocks"]) == (32 if k.endswith("loop") else 24), "Incorrect visits")
        for field in ("vision_ms", "generation_ms", "vision_gflop_partial", "answer_tokens"):
            v = np.array([float(r[field]) for r in chosen])
            require(v.min() > 0, "Missing timings")
            close(
                {"mean": float(v.mean()), "median": float(np.median(v)), "p90": float(np.percentile(v, 90))},
                timing["models"][k][field],
            )
    checks = read(folder / "verification.json")
    require(checks["verified"] and checks["file_sha256"] == weights["weights"], "Export mismatch")
    require(set(checks["records"]) == set(expected[:16]), "Wrong questions in export verification")
    for v in checks["records"].values():
        require(set(v) == set(NAMES), "Incomplete export")
        require(all(len(x["merged"]) == len(x["tokens"]) == 64 for x in v.values()), "Missing hashes")


def verify(folder, prior):
    check_inputs(folder / "reserve_inputs.json", 16346)
    require(
        read(folder / "official_wheel.json")["digest"]
        == "sha256:af35ab0ff67e345c9a21d1a15da02048abf4bf3041f2a8cbe11611d7ede34470",
        "Unexpected Mamba package",
    )
    require(
        json_hash(read(folder / "official_modules.json"))
        == "4d0ce987c3eb5c1e762eed06946a31b7d04b6caa9e62451ee2ce614d34732073",
        "Mamba source inventory changed",
    )
    schedule = read(prior / "run/identity.json")
    train = tables(folder / "train_ids.csv")
    order = [r["question_id"] for r in train]
    data = read(folder / "train.json")
    original = read(prior / "selection.json")
    require(len(set(order)) == len(order) == data["questions"] == END, "Different training prefix")
    require(len({r["image_id"] for r in train}) == data["images"] == 17325, "Different training images")
    require(data["manifest_sha256"] == original["train"]["file_sha256"], "Wrong manifest")
    meta = read(folder / "preflight.json")
    require(meta["audit"]["unchanged"], "Preflight changed model")
    info = read(folder / "selection.json")
    require(
        info["plan_sha256"] == digest(HERE / "protocol.md") and info["manifest_sha256"] == RESERVE_SHA,
        "Plan or manifest changed",
    )
    prior_images = read(prior / "independent/selection.json")
    require(info["prior_image_check_sha256"] == prior_images["manifest_sha256"], "Image exclusion list")
    require(info["source_sha256"] == prior_images["source_sha256"], "Unrecognized GQA validation source")
    results = [training(folder, k, meta, schedule, json_hash(order)) for k in TYPES]
    (a, first), (b, second) = results
    for key in ("runtime", "mamba", "mlp_width", "common_sha256", "code"):
        require(a[key] == b[key], "Unmatched " + key)
    reference = list(map(json.loads, (prior / "run/updates.jsonl").read_text().splitlines()))
    for x, y, z in zip(first, second, reference[: len(first)], strict=True):
        require(x["lr"] == y["lr"] == z["lr"], "Unmatched schedule")
    require(
        first[0]["loop"]["nll"] == second[0]["loop"]["nll"] == reference[0]["loop"]["nll"],
        "Baseline first batch changed",
    )
    require(abs(a["parameters"] - b["parameters"]) / b["parameters"] < 0.001, "Parameter mismatch")
    weights = read(folder / "acceptance.json")
    require(weights["runtime"] == a["runtime"] and weights["seen"] == END, "Runtime or step mismatch")
    dev0 = read(prior / "dev/summary.json")
    require(weights["source"]["feedback"] == dev0["head_sha256"][str(END)], "Feedback step changed")
    scores = {}
    for name in ("dev", "reserve"):
        summary = read(folder / name / "summary.json")
        rows = tables(folder / name / "answers.csv")
        is_dev = name == "dev"
        scores[name] = rows
        size = (1000, 930) if is_dev else (16346, 1304)
        require((summary["questions"], summary["images"]) == size, "Unexpected sample size")
        require(
            summary["plan_sha256"] == info["plan_sha256"] and summary["heads"] == weights["source"],
            "Different assessment weights",
        )
        require(summary["role"] == name and summary["audit"]["unchanged"], "Invalid role or adapter state")
        require(
            summary["manifest_sha256"] == (original["dev_sha256"] if is_dev else RESERVE_SHA),
            "Manifest checksum mismatch",
        )
        for item in summary["checks"]:
            require(
                item["grid_checks"] > 0 and item["loss_checks"] > 0 and item["greedy_checks"] > 0,
                "Missing native model comparisons",
            )
        methods = NAMES + tuple("intervene_" + k for k in INTERVENTIONS) if is_dev else NAMES
        for r in rows:
            require(all(1 <= int(r[k + "_tokens"]) <= 32 for k in methods), "Invalid greedy answer length")
        disjoint(rows, train)
        close(summarize(rows, dev=is_dev), summary)
    reserve = scores["reserve"]
    ids = [[r["question_id"], r["image_id"]] for r in reserve]
    require(json_hash(ids) == info["id_order_sha256"], "Reserve order changed")
    for name in ("dev", "heldout", "independent"):
        disjoint(reserve, tables(prior / name / "answers.csv"))
    for row, old in zip(scores["dev"], tables(prior / "dev/answers.csv"), strict=True):
        require(
            row["question_id"] == old["question_id"] and row["image_id"] == old["image_id"],
            "Different dev example",
        )
        for key in ("base", "direct", "loop"):
            for metric in ("tokens", "correct"):
                column = key + "_" + metric
                require(row[column] == old[column], "Unchanged reference failed")
            require(abs(float(row[key + "_nll"]) - float(old[key + "_nll"])) < 2.1e-6, "Reference loss")
    heat = read(folder / "dev/maps.json")
    require(len(heat) == 4, "Missing gate maps")
    for m, r in zip(heat, scores["dev"][:4], strict=True):
        require(m["question_id"] == r["question_id"] and m["image_id"] == r["image_id"], "Map alignment")
        for k in HEADS:
            v = np.array(m["maps"][k])
            require(v.ndim == 2 and v.min() >= 0 and v.max() <= 1, "Invalid gate map")
            require(abs(v.mean() - float(r[k + "_gate"])) < 1e-6, "Map mean")
            require(abs(v.std() - float(r[k + "_std"])) < 1e-6, "Map SD")
    check_cost(folder, scores["dev"], weights)
    check_probe(folder, prior, train, reserve, weights)
    check_location(folder, prior, scores["dev"], weights, original["dev_sha256"])
    print(
        "Verified four 24K runs, 7 methods, 1,000 dev and 16,346 reserve answers per method, "
        "gate interventions, location controls, paired image bootstrap, timing and export checks."
    )


def check_location(folder, prior, dev, weights, manifest):
    path = folder / "location"
    result = read(path / "summary.json")
    audit = result["audit"]
    require(result["plan_sha256"] == digest(HERE / "location_plan.md"), "Location plan")
    require(result["manifest_sha256"] == manifest and result["role"] == "dev", "Location split")
    require(result["heads"] == weights["source"] and audit["unchanged"], "Location weights")
    require(audit["loss_checks"] > 0 and audit["greedy_checks"] > 0, "Missing decoder checks")
    rows = tables(path / "answers.csv")
    eligible = {r["question_id"] for r in tables(prior / "diagnostics/spatial.csv")}
    require({r["question_id"] for r in rows if r["ref_coverage"]} == eligible, "Different masks")
    close(location_summary(rows, dev), result)


def check_probe(folder, prior, train, reserve, weights):
    path = folder / "probe"
    study = read(path / "summary.json")
    require(study["plan_sha256"] == digest(HERE / "probe_plan.md"), "Probe plan")
    require(study["heads"] == weights["source"] and study["audit"]["unchanged"], "Probe model")
    require(study["manifest_sha256"] == RESERVE_SHA and study["reserve_total"] == len(reserve), "Probe data")
    old = read(prior / "readout/summary.json")
    require(old["train_selected_sha256"] == study["train_selected_sha256"], "Changed fit subset")
    require(old["probe_channels"] == study["channels"] and study["ridge"] == 0.1, "Probe model size")
    fit = tables(path / "fit.csv")
    require(fit == tables(prior / "readout/fit.csv") and len(fit) == study["train_used"], "Changed masks")
    disjoint(fit, train)
    disjoint(fit, reserve)
    target = {r["question_id"]: r["image_id"] for r in reserve}
    ranked = tables(path / "ranking.csv")
    for r in ranked:
        require(r["image_id"] == target[r["question_id"]] == target[r["other_id"]], "Different probe images")
        require(0 < float(r["coverage"]) < 0.901 and int(r["positions"]) > 0, "Unexpected probe masks")
    close(probe_summary(ranked), study)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("results/bimamba"))
    p.add_argument("--prior", type=Path, default=Path("results/feedback"))
    args = p.parse_args()
    verify(args.folder, args.prior)
