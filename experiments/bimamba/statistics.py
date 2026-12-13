"""Gate comparisons at fixed model weights using paired resampling of entire images."""

import numpy as np

from experiments.feedback.statistics_gqa import paired, summarize_views

HEADS = ("mlp_direct", "mlp_loop", "bimamba_direct", "bimamba_loop")
NAMES = ("base", "direct", "loop", *HEADS)
CONTRASTS = (
    ("bimamba_loop", "bimamba_direct"),
    ("bimamba_loop", "mlp_loop"),
    ("mlp_loop", "mlp_direct"),
    ("bimamba_direct", "mlp_direct"),
    ("bimamba_loop", "base"),
    ("bimamba_loop", "loop"),
    ("bimamba_loop", "direct"),
    ("direct", "base"),
    ("loop", "direct"),
)
INTERVENTIONS = ("mean", "shuffled", "full")
GATE_STATS = ("gate", "std", "candidate", "accepted", "open_fraction", "close_fraction")
LOCATION = {
    "mlp_direct": "mlp_direct",
    "mlp_loop": "mlp_loop",
    "bimamba_direct": "direct",
    "bimamba_loop": "guided",
}


def intervention(rows, prefix, reference):
    def values(name, metric):
        return np.array([float(r[name + "_" + metric]) for r in rows])

    correct = values(prefix, "correct")
    changed = values(prefix, "answer_changed")
    equal = values(prefix, "visual_equal")
    loss = values(prefix, "nll")
    if not np.isin([correct, changed, equal], [0, 1]).all() or not (loss >= 0).all():
        raise ValueError("Invalid intervention score")
    original = values(reference, "correct")
    delta = correct - original
    dl = loss - values(reference, "nll")
    if (abs(delta) > changed).any() or (correct * original * changed).any():
        raise ValueError("Inconsistent intervention answer")
    if (equal * changed).any() or (equal * abs(dl) > 2e-6).any():
        raise ValueError("Inconsistent intervention at fixed inputs")
    return {
        "nll": paired([r["image_id"] for r in rows], dl),
        "equal_visual_inputs": int(equal.sum()),
        "changed_answers": int(changed.sum()),
        "gains": int((delta > 0).sum()),
        "losses": int((delta < 0).sum()),
    }


def summarize(rows, dev=False):
    ids = [r["image_id"] for r in rows]
    if len({r["question_id"] for r in rows}) != len(rows) or not len(ids):
        raise ValueError("Expected a nonempty set of unique questions")

    def values(k):
        v = np.array([float(r[k]) for r in rows])
        if not np.isfinite(v).all():
            raise ValueError("Nonfinite score")
        return v

    ans = {k: values(k + "_correct") for k in NAMES}
    nll = {k: values(k + "_nll") for k in NAMES}
    out = {"questions": len(ids), "images": len(set(ids)), "by_model": {}, "comparisons": {}}
    for k in NAMES:
        if not np.isin(ans[k], [0, 1]).all() or (nll[k] < 0).any():
            raise ValueError("Bad VQA score")
        summary = {
            "accuracy_pct": float(100 * ans[k].mean()),
            "correct": int(ans[k].sum()),
            "nll": float(nll[k].mean()),
        }
        if k in HEADS:
            for name in GATE_STATS:
                vals = values(k + "_" + name)
                if vals.min() < 0 or (name not in ("candidate", "accepted") and vals.max() > 1):
                    raise ValueError("Bad diagnostic")
                summary[name] = float(vals.mean())
            if (values(k + "_accepted") > values(k + "_candidate") + 1e-7).any():
                raise ValueError("Acceptance exceeded the proposal")
        out["by_model"][k] = summary
    for a, b in CONTRASTS:
        delta = ans[a] - ans[b]
        out["comparisons"][a + "_minus_" + b] = {
            "accuracy_pp": paired(ids, delta * 100),
            "nll": paired(ids, nll[a] - nll[b]),
            "gains": int((delta > 0).sum()),
            "losses": int((delta < 0).sum()),
        }

    def interaction(data):
        return (data["bimamba_loop"] - data["bimamba_direct"]) - (data["mlp_loop"] - data["mlp_direct"])

    out["difference_of_loop_effects"] = {
        "accuracy_pp": paired(ids, 100 * interaction(ans)),
        "nll": paired(ids, interaction(nll)),
    }
    if dev:
        out["interventions"] = {
            k: intervention(rows, "intervene_" + k, "bimamba_loop") for k in INTERVENTIONS
        }
    return out


def location_summary(rows, reference):
    """Development screen. All comparisons use the same questions and the same valid masks."""
    names = ("ref", "rotated", *LOCATION.values())
    for r, old in zip(rows, reference, strict=True):
        if (
            any(r[k] != old[k] for k in ("question_id", "image_id"))
            or any(int(r["ref_" + k]) != int(old["bimamba_loop_" + k]) for k in ("correct", "tokens"))
            or abs(float(r["ref_nll"]) - float(old["bimamba_loop_nll"])) > 2e-6
        ):
            raise ValueError("Original development scores did not replicate")
        for k in names:
            if not (1 <= int(r[k + "_tokens"]) <= 32 and 0 <= float(r[k + "_nll"]) < np.inf):
                raise ValueError("Invalid decoding score")
            if not (0 <= float(r[k + "_std"]) <= 0.5 and 0 <= float(r[k + "_error"]) < 1e-5):
                raise ValueError("Invalid gate spread or squared norm error")
            v = r[k + "_coverage"]
            if (v == "") != (r["ref_coverage"] == "") or (v != "" and not 0 <= float(v) <= 1):
                raise ValueError("Mismatched or invalid coverage")

    result = summarize_views(rows, names)
    valid = [r for r in rows if r["ref_coverage"] != ""]
    ids = [r["image_id"] for r in valid]
    if not ids:
        raise ValueError("Missing localization measurements")
    result["spatial_n"] = len(ids)
    scores = result["by_model"]
    for k in names:
        scores[k].update(
            gate_std=float(np.mean([float(r[k + "_std"]) for r in rows])),
            max_error=max(float(r[k + "_error"]) for r in rows),
            coverage=float(np.mean([float(r[k + "_coverage"]) for r in valid])),
        )
    result["interventions"] = {k: intervention(rows, k, "ref") for k in ("guided", "rotated")}
    for k in ("ref", "rotated"):
        result["guided_minus"][k]["coverage_pp"] = paired(
            ids, [100 * (float(r["guided_coverage"]) - float(r[k + "_coverage"])) for r in valid]
        )
    contrasts = result["guided_minus"]
    result["qualifies"] = all(
        contrasts[k]["accuracy_pp"]["estimate"] > 0 and contrasts[k]["nll"]["estimate"] < 0
        for k in ("ref", "rotated", "direct", "mlp_loop")
    ) and all(contrasts[k]["coverage_pp"]["estimate"] > 0 for k in ("ref", "rotated"))
    return result
