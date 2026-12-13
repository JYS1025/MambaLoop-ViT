"""Encoder-only box ranking, from paired numerical records. Requires only NumPy."""

import numpy as np

from .statistics_gqa import paired

NAMES = ("base", "direct", "loop", "direct43", "loop43")


def soft_auc(scores, target):
    """P(score_fg>score_bg) + 0.5 P(tie), with fractional, independently drawn positions."""
    x, y = np.asarray(scores, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if x.ndim != 1 or y.shape != x.shape or not np.isfinite(x).all():
        raise ValueError("Need one finite score per visual position")
    if not np.all((0 <= y) & (y <= 1)) or not 0 < y.sum() < len(y):
        raise ValueError("Foreground and background weights are required")
    # A tied group shares half its own background mass.
    _, inv = np.unique(x, return_inverse=True)
    pos, neg = np.bincount(inv, y), np.bincount(inv, 1 - y)
    wins = pos @ (np.cumsum(neg) - 0.5 * neg)
    return float(np.clip(wins / (pos.sum() * neg.sum()), 0.0, 1.0))


def readout_summary(rows):
    ids = [r["image_id"] for r in rows]
    if len(set(ids)) != len(rows) or len({r["question_id"] for r in rows}) != len(rows):
        raise ValueError("One evaluation question per image is required")
    data = {key: np.array([float(r[key]) for r in rows]) for key in NAMES}
    if not all(np.all((v >= 0) & (v <= 1)) for v in data.values()):
        raise ValueError("Unexpected AUC")
    effects = {}
    for suffix in ("", "43"):
        for arm, ref in (
            ("loop" + suffix, "base"),
            ("direct" + suffix, "base"),
            ("loop" + suffix, "direct" + suffix),
        ):
            effects[arm + "_minus_" + ref] = paired(ids, data[arm] - data[ref])
    return {
        "images": len(ids),
        "mean_auc": {k: float(v.mean()) for k, v in data.items()},
        "paired_auc": effects,
    }
