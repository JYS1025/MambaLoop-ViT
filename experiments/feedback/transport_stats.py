"""Numerical reconstruction of the within-window intervention on development images."""

import numpy as np

from .statistics_gqa import paired

PATHS = ("normal", "hold_attn", "hold_mlp", "hold_both")
SEEDS = (42, 43)
WINDOW = ("input", *(s + str(i) for i in range(12, 20) for s in ("attn", "block")))
STAGES = (*WINDOW, "tail", "merger")


def name(seed, path):
    return f"s{seed}_{path}"


def sample_ids(rows):
    keys = [r["question_id"] for r in rows]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Each question must occur exactly once")
    return [r["image_id"] for r in rows]


def values(rows, key, *, bounded=False):
    v = np.array([float(r[key]) for r in rows])
    if not np.isfinite(v).all() or (bounded and (v.min() < 0 or v.max() > 1)):
        raise ValueError(key)
    return v


def profile(a, maps, seed):
    ids = sample_ids(a)
    spatial = sample_ids(maps)
    result = {"by_path": {}, "change_from_normal": {}}
    spill = {}
    for step in WINDOW:
        spill[step] = float(values(a, f"s{seed}_spill_{step}", bounded=True).mean())
    if spill["input"] != 0:
        raise ValueError("The stress test changed the unmarked input")
    result["off_support_energy"] = spill
    reference = {}
    for path in PATHS:
        k = name(seed, path)
        correct = values(a, k + "_correct", bounded=True)
        nll = values(a, k + "_nll")
        if not np.isin(correct, [0, 1]).all() or nll.min() < 0:
            raise ValueError("Bad scores")
        detail = result["by_path"][path] = {
            "accuracy_pct": float(100 * correct.mean()),
            "nll": float(nll.mean()),
            "stages": {},
        }
        series = {"accuracy_pp": 100 * correct, "nll": nll}
        for stage in STAGES:
            part = {}
            for quantity in ("gap", "auc", "mean"):
                field = stage + "_" + quantity
                arr = values(maps, k + "_" + field, bounded=quantity == "auc")
                if quantity == "mean" and arr.min() < 0:
                    raise ValueError("Negative change norm")
                part[quantity] = float(arr.mean())
                if stage in ("input", "block19", "merger"):
                    series[field] = arr
            detail["stages"][stage] = part
        if path == "normal":
            reference = series
            continue
        differences = {s: series[s] - reference[s] for s in series}
        if any(differences["input_" + q].any() for q in ("gap", "auc", "mean")):
            raise ValueError("The intervention changed the initial correction")
        result["change_from_normal"][path] = {
            k: paired(ids if k in ("accuracy_pp", "nll") else spatial, v)
            for k, v in differences.items()
            if not k.startswith("input")
        }
    return result


def transport_summary(answers, maps):
    return {
        "questions": len(answers),
        "spatial_questions": len(maps),
        "images": len(set(sample_ids(answers))),
        "spatial_images": len(set(sample_ids(maps))),
        "by_seed": {str(seed): profile(answers, maps, seed) for seed in SEEDS},
    }
