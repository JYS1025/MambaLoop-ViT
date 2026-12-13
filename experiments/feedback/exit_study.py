"""Redistribute the window-exit correction without changing its image-level norm."""

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from looped_vision.gqa_data import file_hash
from looped_vision.trainer import atomic_json
from looped_vision.training import memory_snapshot

from .data import configuration, records
from .diagnose import foreground_delta, validation_boxes
from .encoder import patch_targets, run_blocks
from .evaluate import cpu_text, heads_for, score_features, selection, stamp, tag, write_csv
from .exit_stats import ADDED, REFERENCES, exit_summary
from .runtime import Questions, load
from .spatial_feedback import finish
from .view_study import score_answers

PLAN = Path(__file__).with_name("exit_plan.md")


def redistribute(first, candidate, gate):
    if first.ndim != 2 or candidate.shape != first.shape or gate.shape != (len(first), 1):
        raise ValueError("Expected token states and one gate per patch")
    delta = candidate - first
    raw = delta * gate
    denom = raw.norm()
    ratio = delta.norm() / denom.clamp_min(1e-20)
    # Constant gates are a true identity including for low-amplitude states.
    changed = first + ratio * raw
    return torch.where((gate.max() == gate.min()) | (denom == 0), candidate, changed)


def proposals(engine, seen, heads, q):
    words = engine.model.model.get_input_embeddings()(q).float()
    result = {}
    for arm, head in heads.items():
        delta, logit = head(seen.entry, seen.first, words)
        source = seen.first if arm == "direct" else seen.entry
        u = source + source.square().mean(-1, keepdim=True).sqrt() * delta
        if arm == "loop":
            w = engine.window
            u = run_blocks(engine.vision.blocks, u, seen.metadata, w.start, w.stop)
        gate = logit.sigmoid()
        result[arm] = u
        if arm == "direct":
            result["matched"] = redistribute(seen.first, u, gate)
        else:
            result["guided"] = redistribute(seen.first, u, gate)
            result["rotated"] = redistribute(seen.first, u, gate.flip(0))
    return result


def encode(engine, ds, heads, dev, audit):
    order = sorted(range(len(ds)), key=lambda j: ds.records[j]["image_id"])
    checked = set()
    items = {}
    previous = None
    for i, item in enumerate(DataLoader(ds, batch_size=None, sampler=order, num_workers=2)):
        j = order[i]
        row = ds.records[j]
        grid = tuple(item["profile"]["image_grid_thw"][0])
        if item["id"] != row["id"] or "labels" in item["prompt"]:
            raise ValueError("Unexpected prompt")
        if previous != row["image_id"]:
            previous = row["image_id"]
            pixels = item["prompt"]["pixel_values"].clone()
            seen = engine.observe(pixels.cuda(), grid)
            if dev:
                base = engine.merge(seen)[0]
        q = item["question_ids"].cuda()
        out = proposals(engine, seen, heads, q)
        if grid not in checked:
            for arm, head in heads.items():
                expected = engine.merge(seen, q, head, arm)[0]
                torch.testing.assert_close(finish(engine, out[arm], seen), expected, rtol=0, atol=0)
            for k in ADDED:
                ref = "direct" if k == "matched" else "loop"
                torch.testing.assert_close(
                    (out[k] - seen.first).norm(), (out[ref] - seen.first).norm(), rtol=2e-5, atol=1e-6
                )
            checked.add(grid)
        merged = {k: finish(engine, out[k], seen) for k in ADDED}
        items[j] = {
            "question_id": row["id"],
            "image_id": previous,
            "grid": grid,
            "full": cpu_text(item["full"]),
            "prompt": cpu_text(item["prompt"]),
            "pixels": pixels,
            "features": {k: f.bfloat16().cpu() for k, f in merged.items()},
        }
        if dev:
            items[j]["maps"] = {
                k: ((f - base).norm(dim=-1) / base.norm(dim=-1).clamp_min(1e-12)).cpu()
                for k, f in merged.items()
            }
        if (i + 1) % 500 == 0:
            stamp("window exits", i + 1)
    audit["window_checks"] = len(checked)
    return [items[j] for j in range(len(items))]


def spatial(items, data, args):
    boxes = validation_boxes(data, args.annotations, args.scenes)
    with (args.root / "diagnostics/spatial.csv").open() as stream:
        prior = {r["question_id"]: r for r in csv.DictReader(stream)}
    rows = []
    for item in items:
        qid = item["question_id"]
        mask = patch_targets(boxes[qid], *item["grid"][1:])
        if mask is not None:
            target = mask.reshape(-1, 4).mean(-1)
            row = {"question_id": qid, "image_id": item["image_id"]}
            for k in ADDED:
                row[k] = foreground_delta(item["maps"][k], target)
            for k in ("loop", "direct"):
                row[k] = float(prior[qid][k + "_merged_change"])
            rows.append(row)
    if len(rows) != len(prior):
        raise ValueError("Different development masks")
    return rows


def run(args):
    cfg = configuration()
    dev = args.role == "dev"
    origin = args.root / ("dev" if dev else "heldout")
    checkpoint = selection(args.root / "dev/summary.json", cfg, args.root / "run", require_all=True)
    current = json.loads((origin / "summary.json").read_text())
    if current["selected"] != checkpoint or current["role"] != args.role or current["limited"]:
        raise ValueError("Inconsistent reference")
    report = {
        "role": args.role,
        "plan_sha256": file_hash(PLAN),
        "selected": checkpoint,
        "reference_sha256": file_hash(origin / "summary.json"),
    }
    if not dev:
        path = args.root / "exit_dev/summary.json"
        screen = json.loads(path.read_text())
        if (
            not screen["qualifies"]
            or screen["role"] != "dev"
            or screen["plan_sha256"] != report["plan_sha256"]
        ):
            raise ValueError("Exit intervention did not pass the development rule")
        report["dev_sha256"] = file_hash(path)
    data = records(cfg, args.role)
    args.output.mkdir(parents=True, exist_ok=False)
    with load(cfg) as (engine, proc, base, audit), torch.inference_mode():
        modules, info = heads_for(engine, cfg, args.root / "run", [checkpoint])
        if info[checkpoint] != current["head_sha256"][str(checkpoint)]:
            raise ValueError("Changed reference checkpoint")
        heads = {k: modules[tag(checkpoint, k)] for k in ("direct", "loop")}
        ds = Questions(data, proc, base)
        items = encode(engine, ds, heads, dev, audit)
        score_features(engine.model, items, audit, args.plain)
        answers = score_answers(items, ds, engine, base, audit, args.plain, names=ADDED)
        audit["memory"] = memory_snapshot(torch.device("cuda"))
    with (origin / "answers.csv").open() as f:
        for row, ref in zip(answers, csv.DictReader(f), strict=True):
            if any(row[k] != ref[k] for k in ("question_id", "image_id")):
                raise ValueError("Unmatched examples")
            for key in REFERENCES:
                for metric in ("correct", "tokens", "nll"):
                    name = key + "_" + metric
                    row[name] = ref[name]
    contrast = spatial(items, data, args) if dev else None
    report.update(exit_summary(answers, contrast), audit=audit)
    write_csv(args.output / "answers.csv", answers)
    if dev:
        write_csv(args.output / "spatial.csv", contrast)
    atomic_json(args.output / "summary.json", report)
    stamp("completed", report["by_model"], "qualifies", report["qualifies"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("artifacts/feedback"))
    p.add_argument("--role", choices=("dev", "final"), default="dev")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scenes", type=Path, default=Path("artifacts/feedback/sceneGraphs.zip"))
    p.add_argument(
        "--annotations",
        type=Path,
        default=Path("artifacts/datasets/gqa_100k/annotations/val_balanced_questions.json"),
    )
    p.add_argument("--plain", action="store_true")
    run(p.parse_args())
