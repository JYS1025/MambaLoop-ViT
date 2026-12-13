"""Summaries for reapplying a normalized gate after the shared window."""

from .statistics_gqa import paired, summarize_views

ADDED = ("guided", "matched", "rotated")
REFERENCES = ("direct", "loop", "base")


def exit_summary(rows, contrasts=None):
    out = summarize_views(rows, (*REFERENCES, *ADDED))
    scores = out["by_model"]
    out["qualifies"] = all(
        scores["guided"]["nll"] < scores[k]["nll"] and scores["guided"]["correct"] > scores[k]["correct"]
        for k in ("direct", "loop", "matched")
    )
    if contrasts is not None:
        ids = [r["image_id"] for r in contrasts]
        out["spatial_n"] = len(ids)
        out["spatial"] = {
            k: paired(ids, [float(r[k]) for r in contrasts]) for k in (*ADDED, "direct", "loop")
        }
        for key, ref in (("guided", "loop"), ("matched", "direct"), ("guided", "rotated")):
            out["spatial"][key + "_minus_" + ref] = paired(
                ids, [float(r[key]) - float(r[ref]) for r in contrasts]
            )
    return out
