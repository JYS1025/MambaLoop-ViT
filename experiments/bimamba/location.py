"""Redistribute a frozen head's update on the development set, at fixed squared norm."""

import argparse
import csv
import json
import time
from pathlib import Path

import torch

from experiments.feedback.data import configuration, records
from experiments.feedback.diagnose import validation_boxes
from experiments.feedback.encoder import patch_targets
from experiments.feedback.evaluate import (
    grouped_images,
    score_answers,
    score_features,
    scoring_item,
    stamp,
    write_csv,
)
from experiments.feedback.runtime import Questions, load
from looped_vision.gqa_data import file_hash
from looped_vision.trainer import atomic_json
from looped_vision.training import memory_snapshot

from .evaluate import fitted
from .model import finish, propose
from .statistics import LOCATION, location_summary
from .train import ROOT


def redistribute(gate, logits, weight):
    """Calibrate the log-odds offset for one image. Weight is ||candidate - first||² per patch."""
    if (
        not gate.numel()
        or gate.shape != (len(gate), 1)
        or gate.shape != logits.shape
        or gate.shape != weight.shape
    ):
        raise ValueError("Expected a scalar gate, location logit and weight per patch")
    if not (
        torch.isfinite(logits) & (gate >= 0) & (gate <= 1) & (weight >= 0) & torch.isfinite(weight)
    ).all():
        raise ValueError("Invalid calibration inputs")
    prior = logits.double()
    lo, hi = prior.aminmax()
    weight = weight.double()
    target = (weight * gate.double().square()).sum()
    if (hi == lo) | (target == 0):
        return gate
    # Sigmoid maps the infinite log odds of an exact 0/1 back to that endpoint.
    score = gate.double().logit() + prior
    for _ in range(32):
        mid = (lo + hi) / 2
        above = (weight * (score - mid).sigmoid().square()).sum() > target
        lo, hi = torch.where(above, mid, lo), torch.where(above, hi, mid)
    return (score - (hi + lo) / 2).sigmoid().to(gate.dtype)


def encode(engine, heads, ds):
    items = {}
    for j, (index, row, item, grid, fresh) in enumerate(grouped_images(ds), 1):
        if fresh:
            seen = engine.observe(item["prompt"]["pixel_values"].cuda(), grid)
        ids = item["question_ids"].cuda()
        features, mass, stats = {}, {}, {}
        for name, head in heads.items():
            out = propose(engine, seen, ids, grid, head, name.split("_")[1])
            # Calibrate on the CPU. Only the three small scalar maps leave the GPU.
            weight = out.delta.double().square().sum(-1, keepdim=True).cpu()
            gate, loc = out.gate.cpu(), out.location_logits.cpu()
            original = (weight * gate.double().square()).sum()
            if name == "bimamba_loop":
                # Reversing the merge groups AND their 2x2 interiors rotates the map by 180°.
                views = {"ref": gate, "rotated": redistribute(gate, loc.flip(0), weight)}
            else:
                views = {}
            views[LOCATION[name]] = redistribute(gate, loc, weight)
            for key, g in views.items():
                energy = weight * g.double().square()
                total = energy.sum()
                if not (total > 0 and ((g >= 0) & (g <= 1)).all()):
                    raise ValueError("Missing update or invalid gate")
                mass[key] = energy / total
                stats[key + "_std"] = float(g.std(unbiased=False))
                stats[key + "_error"] = float(abs(total / original - 1))
                if not stats[key + "_error"] < 1e-5:
                    raise ValueError("Squared update norm changed")
                features[key] = finish(engine, seen, out.state(g.to(ids.device))).bfloat16().cpu()
        items[index] = scoring_item(row, item, features, mass=mass, stats=stats, grid=grid)
        if j % 500 == 0:
            stamp("encoded", j)
    return [items[i] for i in range(len(ds))]


def run(dest):
    cfg = configuration()
    data = records(cfg, "dev")
    dev = ROOT / "dev"
    reference = json.loads((dev / "summary.json").read_text())
    dest.mkdir(parents=True, exist_ok=False)
    with load(cfg) as (engine, proc, base, audit), torch.inference_mode():
        _, heads, hashes = fitted(engine, ROOT, cfg)
        if hashes != reference["heads"] or file_hash(Path(cfg["dev"])) != reference["manifest_sha256"]:
            raise ValueError("Different development inputs or weights")
        ds = Questions(data, proc, base)
        start = time.monotonic()
        items = encode(engine, heads, ds)
        audit["vision_seconds"] = time.monotonic() - start
        score_features(engine.model, items, audit, False)
        rows = score_answers(
            items,
            ds,
            engine,
            base,
            audit,
            False,
            names=("ref", "rotated", *LOCATION.values()),
            comparisons=[("guided", "ref"), ("rotated", "ref")],
        )
        audit["memory"] = memory_snapshot(torch.device("cuda"))

    boxes = validation_boxes(
        data,
        Path("artifacts/datasets/gqa_100k/annotations/val_balanced_questions.json"),
        Path("artifacts/feedback/sceneGraphs.zip"),
    )
    for row, item in zip(rows, items, strict=True):
        mask = patch_targets(boxes[row["question_id"]], *item["grid"][1:])
        row.update(item["stats"])
        for key, m in item["mass"].items():
            row[key + "_coverage"] = "" if mask is None else float((m * mask).sum())
    with (dev / "answers.csv").open() as stream:
        result = location_summary(rows, csv.DictReader(stream))
    result.update(
        role="dev",
        audit=audit,
        heads=hashes,
        plan_sha256=file_hash(Path(__file__).with_name("location_plan.md")),
        manifest_sha256=reference["manifest_sha256"],
    )
    write_csv(dest / "answers.csv", rows)
    atomic_json(dest / "summary.json", result)
    stamp("complete", result["qualifies"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "location")
    run(parser.parse_args().output)
