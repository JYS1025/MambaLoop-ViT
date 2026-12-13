"""Descriptive sensitivity to head initialization and question type. No checkpoint selection."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .statistics_gqa import paired

SPLITS = ("dev", "heldout", "independent")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    raw = stream.getvalue().encode()
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("Refusing to replace a different summary")
        return
    with path.open("xb") as out:
        out.write(raw)


def topics(sources):
    rows = []
    for split, (path, digest) in sources.items():
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Source changed")
        for line in raw.splitlines():
            r = json.loads(line)
            rows.append(
                {
                    "split": split,
                    "question_id": r["id"],
                    "image_id": r["image_id"],
                    "semantic": r["types"]["semantic"],
                    "structural": r["types"]["structural"],
                }
            )
    return rows


def describe(split, labels, primary, repeat):
    # The two trainings have identical images and questions. Keep their joint
    # per-question average inside one image draw, never stack them as iid examples.
    for row, a, b in zip(labels, primary, repeat, strict=True):
        if any(row[k] != a[k] or a[k] != b[k] for k in ("question_id", "image_id")):
            raise ValueError("Question order mismatch")
        if a["base_correct"] != b["base_correct"]:
            raise ValueError("Baseline differed")
    ids = np.array([r["image_id"] for r in labels])

    def numbers(data, key):
        return np.array([int(r[key + "_correct"]) for r in data])

    base = numbers(primary, "base")
    direct = np.stack([numbers(x, "direct") for x in (primary, repeat)])
    loop = np.stack([numbers(x, "loop") for x in (primary, repeat)])
    groups = [("all", "all", np.ones(len(labels), dtype=bool))]
    for k in ("semantic", "structural"):
        tags = np.array([r[k] for r in labels])
        for tag in np.unique(tags).tolist():
            groups.append((k, tag, tags == tag))
    out = []
    for k, tag, use in groups:
        lm = loop[:, use]
        dr = direct[:, use]
        images = ids[use]
        diff = lm - dr
        rec = {
            "split": split,
            "dimension": k,
            "group": tag,
            "questions": len(images),
            "images": len(set(images)),
            "base_pct": float(base[use].mean() * 100),
            "direct_pct": float(dr.mean() * 100),
            "loop_pct": float(lm.mean() * 100),
            "loop_wins_both": int(np.all(diff == 1, axis=0).sum()),
            "direct_wins_both": int(np.all(diff == -1, axis=0).sum()),
            "single_seed_change": int((np.abs(diff).sum(axis=0) == 1).sum()),
            "opposite": int((diff[0] * diff[1] == -1).sum()),
        }
        for ref, delta in (("direct", diff), ("base", lm - base[use])):
            key = "loop_minus_" + ref
            rec[key + "_42"] = float(100 * delta[0].mean())
            rec[key + "_43"] = float(100 * delta[1].mean())
            stats = paired(images, 100 * delta.mean(axis=0))
            rec[key + "_pp"] = stats["estimate"]
            rec[key + "_lo"], rec[key + "_hi"] = stats["ci95"]
        out.append(rec)
    return out


def compute(folder, cats):
    rows = []
    for sub in SPLITS:
        labels = [r for r in cats if r["split"] == sub]
        a = read_csv(folder / sub / "answers.csv")
        b = read_csv(folder / "seed43" / sub / "answers.csv")
        rows.extend(describe(sub, labels, a, b))
    return rows


def run(root, independent):
    source = json.loads((root / "data/selection.json").read_text())
    reserve = json.loads((root / "independent/summary.json").read_text())["manifest_sha256"]
    order = topics(
        {
            "dev": (Path("artifacts/gqa_100k/dev.jsonl"), source["dev_sha256"]),
            "heldout": (root / "data/final.jsonl", source["final"]["file_sha256"]),
            "independent": (independent / "val.jsonl", reserve),
        }
    )
    summary = compute(root, order)
    write_csv(root / "topics.csv", order)
    write_csv(root / "by_type.csv", summary)
    for r in summary:
        if r["group"] == "all":
            print(r["split"], r["loop_minus_direct_pp"], r["loop_minus_direct_lo"], r["loop_minus_direct_hi"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("artifacts/feedback"))
    p.add_argument("--independent-data", type=Path, required=True)
    opts = p.parse_args()
    run(opts.root, opts.independent_data)
