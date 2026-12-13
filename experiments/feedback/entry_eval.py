"""Measure the fixed one-pass placement control on all three sets. No new selection."""

import argparse
import csv
import json
from pathlib import Path

import torch

from looped_vision.gqa_data import file_hash
from looped_vision.trainer import atomic_json
from looped_vision.training import memory_snapshot

from .data import DEFAULT, configuration, records
from .entry import PLAN, STEPS, Entry
from .entry_stats import entry_summary
from .evaluate import grouped_images, score_answers, score_features, scoring_item, stamp, write_csv
from .replication import read
from .runtime import Questions, load


def encode(engine, head, ds, audit):
    control = Entry(engine)
    checks = set()
    items = {}
    for i, (idx, row, item, grid, fresh) in enumerate(grouped_images(ds)):
        if fresh:
            pixels = item["prompt"]["pixel_values"].cuda()
            source = control.observe(pixels, grid)
            if grid not in checks:
                reference = engine.observe(pixels, grid)
                torch.testing.assert_close(reference.entry, source.entry, rtol=0, atol=0)
                checks.add(grid)
        f = control.merge(source, item["question_ids"].cuda(), head)[0]
        items[idx] = scoring_item(row, item, {"entry": f.bfloat16().cpu()})
        if (i + 1) % 500 == 0:
            stamp("entry encoded", i + 1)
    audit["vision_grid_checks"] = len(checks)
    return [items[i] for i in range(len(ds))]


def evaluate(args):
    cfg = configuration(args.config)
    checkpoint = args.root / "entry/run/latest.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    ident = saved["identity"]
    primary = json.loads((args.root / "run/identity.json").read_text())
    if saved["seen"] != STEPS or ident != {
        **primary,
        "until": STEPS,
        "entry_sha256": file_hash(PLAN.with_name("entry.py")),
        "plan_sha256": file_hash(PLAN),
    }:
        raise ValueError("Changed placement control")
    if cfg != ident["config"]:
        raise ValueError("Changed training config")
    with load(cfg) as (engine, proc, base, audit), torch.inference_mode():
        head = engine.new_head(cfg)
        head.load_state_dict(saved["head"])
        head.requires_grad_(False).eval()
        for sub, role in [("dev", "dev"), ("heldout", "final"), ("independent", "independent")]:
            folder = args.root / "entry" / sub
            origin = args.root / sub
            ref = json.loads((origin / "summary.json").read_text())
            if ref["selected"] != STEPS or ref["role"] != role or ref["limited"]:
                raise ValueError("Incorrect reference")
            link = {
                "role": role,
                "reference_sha256": file_hash(origin / "summary.json"),
                "entry_sha256": file_hash(checkpoint),
                "plan_sha256": file_hash(PLAN),
            }
            if args.resume and (folder / "summary.json").exists():
                old = json.loads((folder / "summary.json").read_text())
                if any(old[k] != v for k, v in link.items()):
                    raise ValueError("Refusing to skip an incompatible evaluation")
                continue
            folder.mkdir(exist_ok=True, parents=True)
            if any(folder.iterdir()):
                raise FileExistsError(folder)
            raw = (
                read(args.independent_data, ref["manifest_sha256"])
                if role == "independent"
                else records(cfg, role)
            )
            ds = Questions(raw, proc, base)
            stats = {}
            stamp("start", role, len(ds))
            items = encode(engine, head, ds, stats)
            score_features(engine.model, items, stats, args.plain)
            scores = score_answers(items, ds, engine, base, stats, args.plain, names=("entry",))
            with (origin / "answers.csv").open() as f:
                report = entry_summary(scores, list(csv.DictReader(f)))
            report.update(link, checks=stats, memory=memory_snapshot(torch.device("cuda")))
            write_csv(folder / "answers.csv", scores)
            atomic_json(folder / "summary.json", report)
            stamp(role, "entry", report["entry"])
            del items
    atomic_json(args.root / "entry/evaluation.json", audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT)
    p.add_argument("--root", type=Path, default=Path("artifacts/feedback"))
    p.add_argument("--independent-data", type=Path, required=True)
    p.add_argument("--plain", action="store_true")
    p.add_argument("--resume", action="store_true")
    evaluate(p.parse_args())
