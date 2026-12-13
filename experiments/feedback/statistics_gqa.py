"""Question-weighted metrics with paired resampling of whole images."""

import numpy as np


def select_checkpoint(values):
    """Joint selection never uses the gap between the two arms."""
    if not values or not all(np.isfinite([v["loop"], v["direct"]]).all() for v in values.values()):
        raise ValueError("Missing or invalid validation losses")
    return min(values, key=lambda step: (values[step]["loop"] + values[step]["direct"], int(step)))


def paired(ids, delta, *, draws=5000, seed=42):
    y = np.asarray(delta, dtype=float)
    n = len(ids)
    if y.ndim != 1 or len(y) != n or not np.isfinite(y).all() or not n:
        raise ValueError("Expected one paired difference per question")
    _, index = np.unique(np.asarray(ids), return_inverse=True)
    w = np.bincount(index)
    sums = np.bincount(index, weights=y)
    rng = np.random.default_rng(seed)
    boot = []
    for start in range(0, draws, 100):
        sample = rng.integers(len(w), size=(min(100, draws - start), len(w)))
        boot.extend(sums[sample].sum(1) / w[sample].sum(1))
    lo2, lo, hi, hi2 = np.percentile(boot, [1.25, 2.5, 97.5, 98.75]).tolist()
    return {"estimate": float(y.mean()), "ci95": [lo, hi], "ci97_5": [lo2, hi2]}


def summarize(rows):
    names = ["base", "direct", "loop"]
    ids = [r["image_id"] for r in rows]
    if len({r["question_id"] for r in rows}) != len(rows):
        raise ValueError("Each question must occur exactly once")
    result = {"questions": len(rows), "images": len(set(ids)), "by_model": {}, "comparisons": {}}
    for name in names:
        data = result["by_model"][name] = {}
        for metric in ["correct", "nll", "gate", "gate_std", "rms_correction", "cap"]:
            k = name + "_" + metric
            if k not in rows[0]:
                continue
            x = np.array([float(r[k]) for r in rows])
            if not np.isfinite(x).all():
                raise ValueError("Non-finite evaluation")
            if metric == "correct":
                if not np.isin(x, [0, 1]).all():
                    raise ValueError("Correctness must be binary")
                data["correct"] = int(x.sum())
                data["accuracy_pct"] = float(x.mean() * 100)
            elif metric == "cap":
                data["cap_hits"] = int(x.sum())
            else:
                data[metric] = float(x.mean())
    for key, base in [("loop", "base"), ("loop", "direct"), ("direct", "base")]:
        d = result["comparisons"][key + "_minus_" + base] = {}
        for metric in ["correct", "nll"]:
            if key + "_" + metric not in rows[0]:
                continue
            delta = np.array([float(r[key + "_" + metric]) - float(r[base + "_" + metric]) for r in rows])
            if metric == "correct":
                d["accuracy_pp"] = paired(ids, 100 * delta)
                d["gains"] = int((delta > 0).sum())
                d["losses"] = int((delta < 0).sum())
                d["changed_strings"] = sum(1 - int(r[key + "_same_" + base]) for r in rows)
            else:
                d["nll"] = paired(ids, delta)
    return result


VARIANTS = ("intact", "other_question", "constant", "rotated")
MAPS = ("gate", "rms", "merged_change")


def summarize_diagnostics(answers, spatial):
    arms = ("direct", "loop")

    def effect(rows, key, baseline=None):
        return paired(
            [r["image_id"] for r in rows],
            [float(r[key]) - (float(r[baseline]) if baseline else 0) for r in rows],
        )

    out = {
        "questions": len(answers),
        "spatial_n": len(spatial),
        "images": len({r["image_id"] for r in spatial}),
        "matched_length": sum(int(r["matched_length"]) for r in answers),
    }
    for arm in arms:
        data = out[arm] = {}
        for key in VARIANTS[1:]:
            data[key + "_nll_shift"] = effect(answers, arm + "_" + key, arm + "_intact")
        for name in ("relative_change", "cosine", "bf16_relative", "bf16_changed"):
            data[name] = effect(answers, arm + "_" + name)
        for name in MAPS:
            k = arm + "_" + name
            data[name] = effect(spatial, k)
            data[name + "_vs_rotation"] = effect(spatial, k, k + "_rotated")
    out["loop_minus_direct"] = {name: effect(spatial, "loop_" + name, "direct_" + name) for name in MAPS}
    return out


VIEWS = ("direct", "guided", "other", "center")
CANDIDATES = {"mix35": (0.35, 1), "last35": (0.35, 0), "mix60": (0.60, 1), "last60": (0.60, 0)}


def select_view(values):
    if set(values) != {"direct", *CANDIDATES} or not np.isfinite(list(values.values())).all():
        raise ValueError("Incomplete set of spatial controls")
    return min(CANDIDATES, key=lambda k: (values[k], CANDIDATES[k][0], -CANDIDATES[k][1]))


def summarize_views(rows, names=VIEWS):
    ids = [r["image_id"] for r in rows]
    if len(rows) != len({r["question_id"] for r in rows}):
        raise ValueError("Duplicate question")
    scores = {}
    comparisons = {}
    for k in names:
        hits = np.array([int(r[k + "_correct"]) for r in rows])
        if not np.isin(hits, [0, 1]).all():
            raise ValueError("Invalid correctness")
        scores[k] = {
            "correct": int(hits.sum()),
            "accuracy_pct": float(hits.mean() * 100),
            "nll": float(np.mean([float(r[k + "_nll"]) for r in rows])),
        }
        if k != "guided":
            d = np.array([int(r["guided_correct"]) for r in rows]) - hits
            shift = [float(r["guided_nll"]) - float(r[k + "_nll"]) for r in rows]
            comparisons[k] = {
                "accuracy_pp": paired(ids, 100 * d),
                "nll": paired(ids, shift),
                "gains": int((d > 0).sum()),
                "losses": int((d < 0).sum()),
            }
    return {
        "questions": len(rows),
        "images": len(set(ids)),
        "by_model": scores,
        "guided_minus": comparisons,
        "improves_both": scores["guided"]["nll"] < scores["direct"]["nll"]
        and scores["guided"]["correct"] > scores["direct"]["correct"],
    }


SCALES = ("direct", "fixed", "guided", "mean", "rotated")
STRENGTHS = {"half": 0.5, "full": 1.0}


def select_strength(scores):
    required = {f"{k}_{s}" for k in ("fixed", "guided") for s in STRENGTHS}
    if set(scores) != required or not np.isfinite(list(scores.values())).all():
        raise ValueError("Need all paired development losses")
    return min(STRENGTHS, key=lambda s: (scores["fixed_" + s] + scores["guided_" + s], STRENGTHS[s]))
