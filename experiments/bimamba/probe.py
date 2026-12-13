"""Probe merged tokens under a matched and an alternate same-image question."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from experiments.feedback.data import configuration, records
from experiments.feedback.diagnose import validation_boxes
from experiments.feedback.encoder import patch_targets
from experiments.feedback.evaluate import stamp, write_csv
from experiments.feedback.readout import Inputs, Ridge, centered, training_subset
from experiments.feedback.readout_stats import soft_auc
from experiments.feedback.runtime import load
from looped_vision.gqa_data import file_hash, object_hash
from looped_vision.trainer import atomic_json
from looped_vision.training import memory_snapshot

from .evaluate import RESERVE, fitted
from .model import finish, propose
from .prepare import read_reserve
from .probe_stats import probe_summary, shift_questions
from .statistics import HEADS, NAMES
from .train import ROOT

PLAN = Path(__file__).with_name("probe_plan.md")


def features(engine, heads, seen, ids, grid):
    for name in NAMES:
        if name in HEADS:
            out = propose(engine, seen, ids, grid, heads[name], name.split("_")[1])
            z = finish(engine, seen, out.state())
        else:
            z = engine.merge(seen, ids if name != "base" else None, heads.get(name), name)[0]
        if z.dtype != torch.float32:
            raise ValueError("Unexpected visual output type")
        yield name, centered(z)


def fit(engine, heads, data, rows):
    fit_rows = []
    models = {k: Ridge() for k in NAMES}
    for i, (pixels, shape, words) in enumerate(DataLoader(data, batch_size=None, num_workers=2)):
        grid = tuple(shape.tolist())
        r = rows[i]
        mask = patch_targets(r["boxes"], *grid[1:])
        if mask is None:
            continue
        coverage = mask.double().reshape(-1, 4).mean(1)
        seen = engine.observe(pixels.cuda(), grid)
        for k, x in features(engine, heads, seen, words.cuda(), grid):
            models[k].add(x, coverage)
        fit_rows.append(
            {
                "question_id": r["id"],
                "image_id": r["image_id"],
                "positions": len(coverage),
                "coverage": float(coverage.mean()),
            }
        )
        if len(fit_rows) % 500 == 0:
            stamp("fit", len(fit_rows))
    return fit_rows, {k: v.fit() for k, v in models.items()}


def predict(engine, heads, data, rows, weights):
    # Only the inputs and the two IDs are used before the prediction pass closes.
    previous = None
    outputs = {}
    for j, (pixels, shape, words) in enumerate(DataLoader(data, batch_size=None, num_workers=2)):
        grid = tuple(shape.tolist())
        image = rows[j]["image_id"]
        if image != previous:
            seen = engine.observe(pixels.cuda(), grid)
            previous = image
        vals = [x @ weights[k] for k, x in features(engine, heads, seen, words.cuda(), grid)]
        scores = torch.stack(vals).cpu().numpy()
        if scores.shape[1] * 4 != len(pixels):
            raise ValueError("Unexpected merge")
        outputs[rows[j]["id"]] = (grid, scores)
        if (j + 1) % 500 == 0:
            stamp("probe", j + 1, "of", len(data))
    return outputs


def score(rows, outputs, boxes):
    groups = defaultdict(dict)
    for r in rows:
        q = r["id"]
        grid, _ = outputs[q]
        mask = patch_targets(boxes[q], *grid[1:])
        if mask is not None:
            groups[r["image_id"]][q] = mask.double().reshape(-1, 4).mean(1).numpy()
    rows_out = []
    for image, masks in sorted(groups.items()):
        if len(masks) < 2:
            continue
        for q, alt in shift_questions(list(masks)):
            first, a = outputs[q]
            second, b = outputs[alt]
            if first != second or (a[0] != b[0]).any():
                raise ValueError("Expected the same unconditioned image")
            coverage = masks[q]
            row = {
                "question_id": q,
                "image_id": image,
                "other_id": alt,
                "positions": len(coverage),
                "coverage": float(coverage.mean()),
            }
            for i, k in enumerate(NAMES):
                row[k] = soft_auc(a[i], coverage)
                row[k + "_other"] = soft_auc(b[i], coverage)
            rows_out.append(row)
    return rows_out


def run(args):
    cfg = configuration()
    train = training_subset(records(cfg, "train"))
    reserve = read_reserve(args.reserve, RESERVE)
    if {r["image_id"] for r in reserve} & {r["image_id"] for r in train}:
        raise ValueError("Train and reserve overlap")
    out = args.root / "probe"
    out.mkdir(exist_ok=False, parents=True)
    with load(cfg) as (engine, proc, base, audit), torch.inference_mode():
        direct, candidates, hashes = fitted(engine, args.root, cfg)
        if hashes != json.loads((args.root / "reserve/summary.json").read_text())["heads"]:
            raise ValueError("Weights differ from the evaluated heads")
        heads = {**direct, **candidates}
        used, weights = fit(engine, heads, Inputs(train, proc, base), train)
        scores = predict(engine, heads, Inputs(reserve, proc, base), reserve, weights)
        audit["memory"] = memory_snapshot(torch.device("cuda"))
    boxes = validation_boxes(reserve, args.annotations, args.scenes)
    ranked = score(reserve, scores, boxes)
    result = probe_summary(ranked)
    result.update(
        train_selected_sha256=object_hash([r["id"] for r in train]),
        train_selected=len(train),
        train_used=len(used),
        reserve_total=len(reserve),
        manifest_sha256=RESERVE,
        plan_sha256=file_hash(PLAN),
        heads=hashes,
        channels=len(weights["base"]),
        ridge=0.1,
        audit=audit,
    )
    write_csv(out / "fit.csv", used)
    write_csv(out / "ranking.csv", ranked)
    atomic_json(out / "summary.json", result)
    stamp("paired masks", len(ranked), "images", result["images"])
    stamp("AUC", {k: round(v["auc"], 6) for k, v in result["models"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--reserve", type=Path, default=ROOT / "data")
    p.add_argument("--scenes", type=Path, default=Path("artifacts/feedback/sceneGraphs.zip"))
    p.add_argument(
        "--annotations",
        type=Path,
        default=Path("artifacts/datasets/gqa_100k/annotations/val_balanced_questions.json"),
    )
    run(p.parse_args())
