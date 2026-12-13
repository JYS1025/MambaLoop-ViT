"""Exploratory scale feedback at a constant number of tokens after block 12.

The higher density prefix uses the source RGB image. Both Fixed and Guided
receive that information. Only the latter needs to run the 12--19 window twice.
See scale_plan.md for the two equally expensive mean/rotated controls.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from looped_vision.gqa_data import file_hash, object_hash
from looped_vision.trainer import atomic_json
from looped_vision.training import memory_snapshot

from .data import DEFAULT, configuration, records
from .encoder import run_blocks
from .evaluate import cpu_text, heads_for, score_features, selection, stamp, tag, write_csv
from .runtime import Questions, Seen, load
from .spatial_feedback import Layout, finish, summary
from .statistics_gqa import SCALES, STRENGTHS, select_strength, summarize_views
from .view_study import check_dev, score_answers

PLAN = Path(__file__).with_name("scale_plan.md")


def pool_fine(features, h, w):
    # One 2x2 merge group of the fine grid is one patch of the
    # original grid. Consecutive groups are in raster order.
    if features.ndim != 2 or len(features) != 4 * h * w:
        raise ValueError("Fine grid is not aligned with the input")
    return Layout(h, w).native(features.reshape(h, w, 4, -1).mean(2))


def match_rms(source, target):
    if source.shape != target.shape or source.dtype != torch.float32 or target.dtype != torch.float32:
        raise ValueError("Expected aligned FP32 inputs")
    scale = source.square().mean(-1, keepdim=True).sqrt()
    return target * (scale / target.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-12))


def fine_image(processor, path, grid, patch):
    _, h, w = grid
    with Image.open(path) as source:
        image = source.convert("RGB").resize(
            (w * patch * 2, h * patch * 2), resample=Image.Resampling.BICUBIC
        )
    hi = processor.image_processor(images=[image], return_tensors="pt", do_resize=False)
    high_grid = tuple(hi["image_grid_thw"][0].tolist())
    if high_grid != (1, h * 2, w * 2) or len(hi["pixel_values"]) != 4 * h * w:
        raise ValueError("Image processor changed the fine grid")
    return hi["pixel_values"], high_grid


def fine_entry(engine, proc, path, grid, source):
    tower = engine.vision
    pixels, hi = fine_image(proc, path, grid, tower.config.patch_size)
    with torch.autocast("cuda", enabled=False):
        pos, metadata = engine._layout(hi)
        start = tower.patch_embed(pixels.cuda().float()) + pos
        hidden = run_blocks(tower.blocks, start, metadata, 0, engine.window.start)
        return match_rms(source, pool_fine(hidden, *grid[1:]))


def fusion(entry, fine, gate, arm, strength):
    if not 0 <= strength <= 1 or entry.shape != fine.shape:
        raise ValueError("Invalid aligned scale mixture")
    if arm == "fixed":
        weight = 0.4
    else:
        if gate is None or gate.shape != (len(entry), 1):
            raise ValueError("Feedback variants require the first-pass gate")
        if arm == "guided":
            weight = gate
        elif arm == "rotated":
            weight = gate.flip(0)
        elif arm == "mean":
            weight = gate.mean()
        else:
            raise ValueError("Unknown scale control")
    return entry + (strength * weight) * (fine - entry)


def revisit(engine, head, q, initial, fine, arm, strength, gate=None):
    entry = fusion(initial.entry, fine, gate, arm, strength)
    span = engine.window
    second = run_blocks(engine.vision.blocks, entry, initial.metadata, span.start, span.stop)
    return engine.merge(Seen(entry, second, initial.metadata), q, head, "direct")[0]


def encode(engine, ds, head, chosen, audit):
    before = time.monotonic()
    order = sorted(range(len(ds)), key=lambda i: ds.records[i]["image_id"])
    items = {}
    previous = None
    checks = set()
    for j, item in enumerate(DataLoader(ds, sampler=order, batch_size=None, num_workers=2)):
        index = order[j]
        r = ds.records[index]
        if item["id"] != r["id"] or "labels" in item["prompt"]:
            raise ValueError("Incorrect generation inputs")
        grid = tuple(item["profile"]["image_grid_thw"][0])
        if previous != r["image_id"]:
            previous = r["image_id"]
            pixels = item["prompt"]["pixel_values"].clone()
            initial = engine.observe(pixels.cuda(), grid)
            fine = fine_entry(engine, ds.processor, r["image"], grid, initial.entry)
        q = item["question_ids"].cuda()
        state, gate = summary(engine, initial, head, q)
        features = {}
        if grid not in checks:
            zero = revisit(engine, head, q, initial, fine, "guided", 0, gate)
            torch.testing.assert_close(zero, finish(engine, state, initial), atol=0, rtol=0)
            torch.testing.assert_close(fine.norm(dim=-1), initial.entry.norm(dim=-1), atol=1e-6, rtol=1e-5)
            checks.add(grid)
        if chosen is None:
            policies = [
                (arm + "_" + name, arm, strength)
                for name, strength in STRENGTHS.items()
                for arm in ("fixed", "guided")
            ]
        else:
            features["direct"] = finish(engine, state, initial).bfloat16().cpu()
            policies = [(arm, arm, STRENGTHS[chosen]) for arm in SCALES if arm != "direct"]
        for k, arm, a in policies:
            # Fixed receives neither the first H nor the learned map in the fusion.
            g = None if arm == "fixed" else gate
            features[k] = revisit(engine, head, q, initial, fine, arm, a, g).bfloat16().cpu()
        items[index] = {
            "question_id": r["id"],
            "image_id": r["image_id"],
            "features": features,
            "full": cpu_text(item["full"]),
            "prompt": cpu_text(item["prompt"]),
            "pixels": pixels,
        }
        if (j + 1) % 500 == 0:
            stamp("two scales", j + 1, "seconds", round(time.monotonic() - before, 1))
    audit.update(vision_grid_checks=len(checks), vision_seconds=time.monotonic() - before)
    return [items[i] for i in range(len(ds))]


def permitted(path, common):
    result = json.loads(path.read_text())
    if result["role"] != "dev" or result["questions"] != 1000 or not result["improves_both"]:
        raise ValueError("Scale extension did not qualify")
    if result["chosen"] != select_strength(result["screen"]) or not all(
        result[k] == v for k, v in common.items()
    ):
        raise ValueError("Selected setting or checkpoint changed")
    return result["chosen"]


def run(cfg, args):
    step = selection(args.selection, cfg, args.run, require_all=True)
    common = {
        "selected": step,
        "plan_sha256": file_hash(PLAN),
        "main_dev_sha256": file_hash(args.selection),
        "config_sha256": object_hash(cfg),
        "head_sha256": file_hash(args.run / f"heads_{step:06d}.pt"),
    }
    chosen = None if args.role == "dev" else permitted(args.dev, common)
    rows = records(cfg, args.role)
    report = {**common, "role": args.role}
    args.output.mkdir(parents=True, exist_ok=False)
    with load(cfg) as (engine, proc, base, audit), torch.inference_mode():
        heads, _ = heads_for(engine, cfg, args.run, [step])
        head = heads[tag(step, "direct")]
        ds = Questions(rows, proc, base)
        if chosen is None:
            stats = {}
            items = encode(engine, ds, head, None, stats)
            score_features(engine.model, items, stats, args.plain)
            screen = [
                {"question_id": r["question_id"], "image_id": r["image_id"], **r["losses"]} for r in items
            ]
            values = {k: float(np.mean([v[k] for v in screen])) for k in items[0]["losses"]}
            chosen = select_strength(values)
            write_csv(args.output / "screen.csv", screen)
            report.update(screen=values, screen_audit=stats)
            del items
            stamp("scale screen", values, chosen)
        items = encode(engine, ds, head, chosen, audit)
        score_features(engine.model, items, audit, args.plain)
        answers = score_answers(items, ds, engine, base, audit, args.plain, names=SCALES)
        if args.role == "dev":
            check_dev(answers, args.selection.parent / "answers.csv", screen, "guided_" + chosen)
            for row, v in zip(answers, screen, strict=True):
                if abs(row["fixed_nll"] - v["fixed_" + chosen]) > 2e-6:
                    raise ValueError("Fixed control prediction changed")
        else:
            report["scale_dev_sha256"] = file_hash(args.dev)
        report.update(summarize_views(answers, names=SCALES))
        audit.update(memory=memory_snapshot(torch.device("cuda")))
    report.update(chosen=chosen, audit=audit)
    write_csv(args.output / "answers.csv", answers)
    atomic_json(args.output / "summary.json", report)
    stamp("completed", report["by_model"], "improves both", report["improves_both"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--run", type=Path, default=Path("artifacts/feedback/run"))
    p.add_argument("--role", choices=["dev", "final"], default="dev")
    p.add_argument("--selection", type=Path, default=Path("artifacts/feedback/dev/summary.json"))
    p.add_argument("--dev", type=Path, default=Path("artifacts/feedback/scales_dev/summary.json"))
    p.add_argument("--plain", action="store_true")
    options = p.parse_args()
    run(configuration(options.config), options)
