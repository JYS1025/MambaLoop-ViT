"""Gate comparisons at fixed model weights using paired resampling of entire images."""

import numpy as np

from experiments.feedback.statistics_gqa import paired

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
        out["interventions"] = {}
        for k in INTERVENTIONS:
            prefix = "intervene_" + k + "_"
            correct = values(prefix + "correct")
            changed = values(prefix + "answer_changed")
            equal = values(prefix + "visual_equal")
            loss = values(prefix + "nll")
            if not np.isin([correct, changed, equal], [0, 1]).all() or (loss < 0).any():
                raise ValueError("Invalid intervention score")
            delta = correct - ans["bimamba_loop"]
            dl = loss - nll["bimamba_loop"]
            if (abs(delta) > changed).any() or (correct * ans["bimamba_loop"] * changed).any():
                raise ValueError("Inconsistent intervention answer")
            if (equal * changed).any() or (equal * abs(dl) > 2e-6).any():
                raise ValueError("Inconsistent intervention at fixed inputs")
            out["interventions"][k] = {
                "nll": paired(ids, dl),
                "equal_visual_inputs": int(equal.sum()),
                "changed_answers": int(changed.sum()),
                "gains": int((delta > 0).sum()),
                "losses": int((delta < 0).sum()),
            }
    return out
