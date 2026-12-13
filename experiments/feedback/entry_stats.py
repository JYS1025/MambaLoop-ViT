"""Compare the additional matched placement baseline against the frozen, preselected models."""

import numpy as np

from .statistics_gqa import paired


def entry_summary(rows, reference):
    ids = [r["image_id"] for r in rows]
    if len({r["question_id"] for r in rows}) != len(rows):
        raise ValueError("Repeated entry evaluation")
    for x, y in zip(rows, reference, strict=True):
        if any(x[k] != y[k] for k in ("question_id", "image_id")):
            raise ValueError("Different questions")
    hit = np.array([int(r["entry_correct"]) for r in rows])
    nll = np.array([float(r["entry_nll"]) for r in rows])
    if not np.isin(hit, [0, 1]).all() or not np.isfinite(nll).all():
        raise ValueError("Invalid control scores")
    out = {
        "questions": len(rows),
        "images": len(set(ids)),
        "entry": {
            "correct": int(hit.sum()),
            "accuracy_pct": float(100 * hit.mean()),
            "nll": float(nll.mean()),
        },
        "comparisons": {},
    }
    for arm in ("loop", "direct", "base"):
        delta = np.array([int(r[arm + "_correct"]) for r in reference]) - hit
        change = np.array([float(r[arm + "_nll"]) for r in reference]) - nll
        out["comparisons"][arm + "_minus_entry"] = {
            "accuracy_pp": paired(ids, 100 * delta),
            "nll": paired(ids, change),
            "gains": int((delta > 0).sum()),
            "losses": int((delta < 0).sum()),
        }
    return out
