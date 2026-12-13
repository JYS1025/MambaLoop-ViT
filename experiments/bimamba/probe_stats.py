"""Question-swapping controls on the same image. Reproduction requires only NumPy."""

import hashlib
from collections import defaultdict

import numpy as np

from experiments.feedback.statistics_gqa import paired

from .statistics import CONTRASTS, NAMES


def shift_questions(keys):
    if len(set(keys)) != len(keys) or len(keys) < 2:
        raise ValueError("Expected two or more different questions on one image")
    ordered = sorted(keys, key=lambda q: hashlib.sha256(q.encode()).hexdigest())
    return list(zip(ordered, ordered[1:] + ordered[:1], strict=True))


def probe_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["image_id"]].append(row)
    if not groups or len({r["question_id"] for r in rows}) != len(rows):
        raise ValueError("Probes require unique, paired questions")
    for group in groups.values():
        if [(r["question_id"], r["other_id"]) for r in group] != shift_questions(
            [r["question_id"] for r in group]
        ):
            raise ValueError("Unexpected same-image permutation")
        if len({r["positions"] for r in group}) != 1:
            raise ValueError("Different spatial layouts")
    ids = sorted(groups)

    def means(key):
        result = []
        for i in ids:
            y = np.asarray([float(r[key]) for r in groups[i]])
            if not ((0 <= y) & (y <= 1)).all():
                raise ValueError("Invalid AUC")
            result.append(y.mean())
        return np.asarray(result)

    own = {k: means(k) for k in NAMES}
    other = {k: means(k + "_other") for k in NAMES}
    delta = {k: own[k] - other[k] for k in NAMES}
    if any(float(r["base"]) != float(r["base_other"]) for r in rows):
        raise ValueError("The frozen reference must be independent of the question")
    return {
        "questions": len(rows),
        "images": len(ids),
        "models": {
            k: {
                "auc": float(own[k].mean()),
                "other_auc": float(other[k].mean()),
                "question_effect": paired(ids, delta[k]),
            }
            for k in NAMES
        },
        "comparisons": {
            a + "_minus_" + b: {
                "auc": paired(ids, own[a] - own[b]),
                "question_effect": paired(ids, delta[a] - delta[b]),
            }
            for a, b in CONTRASTS
        },
    }
