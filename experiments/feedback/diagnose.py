"""Development-only interventions and checks on the spatial distribution of visual changes."""

import argparse
import csv
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader

from looped_vision.gqa_data import file_hash
from looped_vision.layout import native_to_raster_indices
from looped_vision.trainer import atomic_json
from looped_vision.training import memory_snapshot

from .data import DEFAULT, configuration, records
from .encoder import apply_feedback, patch_targets
from .evaluate import cpu_text, heads_for, score_nll, selection, stamp, tag, write_csv
from .prepare import SCENES_SHA256, normalized
from .runtime import Questions, load
from .statistics_gqa import VARIANTS, summarize_diagnostics
from .train import ARMS


def alternatives(rows, lengths):
    """Try a cycle per token count. Fall back to the nearest valid length on singleton groups."""
    if len(rows) != len(lengths):
        raise ValueError("Missing length")
    text = [normalized(r["question"]) for r in rows]
    groups = defaultdict(list)
    for i, n in enumerate(lengths):
        groups[n].append(i)

    def valid(i, j):
        return rows[i]["image_id"] != rows[j]["image_id"] and text[i] != text[j]

    other = {}
    for group in groups.values():
        for offset in range(1, len(group)):
            shifted = group[offset:] + group[:offset]
            pairs = list(zip(group, shifted, strict=True))
            if all(valid(i, j) for i, j in pairs):
                other.update(pairs)
                break
        else:
            for i in group:
                eligible = [j for j in range(len(rows)) if valid(i, j)]
                if not eligible:
                    raise ValueError("No different question from another image")
                other[i] = min(eligible, key=lambda j: (abs(lengths[j] - lengths[i]), (j - i) % len(rows)))
    return [other[i] for i in range(len(rows))]


def change_gate(update, gate, mode):
    if mode == "constant":
        replacement = gate.mean()
    elif mode == "rotated":
        # Reversing both the merge-group order and its 2x2 members rotates the entire grid.
        replacement = gate.flip(0)
    else:
        raise ValueError("Unknown gate intervention")
    if not (gate > 0).all():
        raise ValueError("Cannot recover signed directions from zero sigmoid gates")
    return update * (replacement / gate)


def foreground_delta(value, area):
    x = value.flatten().double()
    w = area.flatten().double()
    if x.shape != w.shape or not 0 < w.sum() < len(w) or not torch.isfinite(x).all():
        raise ValueError("Expected compatible maps with foreground and background")
    return float((x * w).sum() / w.sum() - (x * (1 - w)).sum() / (1 - w).sum())


def validation_boxes(rows, annotations, scenes):
    """Load truth only after the forward passes. Never return boxes to the data loader."""
    expected = json.loads(Path("artifacts/gqa_100k/selection.json").read_text())["sources"]["dev"]
    if file_hash(annotations) != expected["sha256"] or file_hash(scenes) != SCENES_SHA256:
        raise ValueError("Unexpected ground-truth source")
    qa = json.loads(annotations.read_text())
    with zipfile.ZipFile(scenes) as archive:
        sg = json.loads(archive.read("val_sceneGraphs.json"))
    result = {}
    for r in rows:
        if r["source_split"] != "val":
            raise ValueError("Only validation images may be analyzed")
        qid = r["id"]
        scene = sg[r["image_id"]]
        w, h = scene["width"], scene["height"]
        refs = qa[qid]["annotations"]
        result[qid] = []
        with Image.open(r["image"]) as obj:
            if obj.size != (w, h):
                continue
        ids = set(map(str, refs["question"].values())) | set(map(str, refs["answer"].values()))
        for identity in sorted(ids):
            obj = scene["objects"].get(identity)
            if obj is None:
                continue
            x, y = obj["x"], obj["y"]
            x1, y1, x2, y2 = (
                max(0, x / w),
                max(0, y / h),
                min(1, (x + obj["w"]) / w),
                min(1, (y + obj["h"]) / h),
            )
            if x1 < x2 and y1 < y2:
                result[qid].append([x1, y1, x2, y2])
    return result


def capture(engine, ds, heads, step):
    words = [
        ds.processor.tokenizer(r["question"], add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        for r in ds.records
    ]
    others = alternatives(ds.records, list(map(len, words)))
    items = []
    for i, item in enumerate(DataLoader(ds, batch_size=None, num_workers=2)):
        grid = item["profile"]["image_grid_thw"][0]
        image = engine.observe(item["prompt"]["pixel_values"].cuda(), grid)
        original = engine.merge(image)[0]
        f = {"base": original.bfloat16().cpu()}
        native = {
            "question_id": item["id"],
            "image_id": ds.records[i]["image_id"],
            "other_question_id": ds.records[others[i]]["id"],
            "matched_length": int(len(words[i]) == len(words[others[i]])),
        }
        maps = {}
        assert torch.equal(item["question_ids"], words[i])
        for arm in ARMS:
            head = heads[tag(step, arm)]
            intact, logits, update = engine.merge(image, words[i].cuda(), head, arm)
            gate = logits.sigmoid()
            f[tag("intact", arm)] = intact.bfloat16().cpu()
            swapped = engine.merge(image, words[others[i]].cuda(), head, arm)[0]
            f[tag("other_question", arm)] = swapped.bfloat16().cpu()
            for mode in ("constant", "rotated"):
                modified = change_gate(update, gate, mode)
                last = apply_feedback(
                    engine.vision.blocks,
                    image.entry,
                    image.first,
                    image.metadata,
                    engine.window,
                    modified,
                    arm,
                )
                f[tag(mode, arm)] = engine.vision.merger(last).bfloat16().cpu()
            rel = (intact - original).norm(dim=-1) / original.norm(dim=-1).clamp_min(1e-12)
            maps[arm] = {
                "gate": gate.flatten().cpu(),
                "rms": update.square().mean(-1).sqrt().cpu(),
                "merged_change": rel.cpu(),
            }
            # How much of the change survives the model's actual BF16 boundary?
            original_bf16 = original.bfloat16()
            intact_bf16 = intact.bfloat16()
            native[arm + "_bf16_changed"] = float((intact_bf16 != original_bf16).float().mean())
            native[arm + "_bf16_relative"] = float(
                (
                    (intact_bf16.float() - original_bf16.float()).norm(dim=-1)
                    / original_bf16.float().norm(dim=-1).clamp_min(1e-12)
                ).mean()
            )
            native[arm + "_relative_change"] = float(rel.mean())
            native[arm + "_cosine"] = float(F.cosine_similarity(intact, original, dim=-1).mean())
        items.append(
            {"full": cpu_text(item["full"]), "features": f, "grid": grid, "maps": maps, "row": native}
        )
        if (i + 1) % 200 == 0:
            stamp("interventions", i + 1)
    return items


def spatial_scores(items, boxes):
    maps = []
    rows = []
    for item in items:
        info = item["row"]
        qid = info["question_id"]
        _, h, w = item["grid"]
        truth = patch_targets(boxes[qid], h, w)
        if truth is None:
            continue
        row = {"question_id": qid, "image_id": info["image_id"], "fraction": float(truth.mean())}
        idx = native_to_raster_indices(h, w, 2)
        heat = {"question_id": qid, "height": h, "width": w, "foreground": truth[idx].reshape(h, w).tolist()}
        for arm in ARMS:
            for name, v in item["maps"][arm].items():
                merged = name == "merged_change"
                t = truth.reshape(-1, 4).mean(-1) if merged else truth
                key = arm + "_" + name
                row[key] = foreground_delta(v, t)
                row[key + "_rotated"] = foreground_delta(v.flip(0), t)
                if len(maps) < 4:
                    heat[key] = (
                        v.reshape(h // 2, w // 2).tolist() if merged else v[idx].reshape(h, w).tolist()
                    )
        rows.append(row)
        if len(maps) < 4:
            maps.append(heat)
    return rows, maps


def audit_loss(items, original):
    with original.open() as f:
        reference = {r["question_id"]: r for r in csv.DictReader(f)}
    results = []
    for item in items:
        row = item["row"]
        previous = reference[row["question_id"]]
        losses = item["losses"]
        row["base_nll"] = losses["base"]
        for name in ("base", *ARMS):
            value = losses[tag("intact", name)]
            if abs(value - float(previous[name + "_nll"])) > 2e-6:
                raise ValueError("Native evaluation failed to reproduce")
        for arm in ARMS:
            for key in VARIANTS:
                row[arm + "_" + key] = losses[tag(key, arm)]
        results.append(row)
    return results


def run(cfg, args):
    step = selection(args.selection, cfg, args.run)
    rows = records(cfg, "dev")
    args.output.mkdir(exist_ok=False, parents=True)
    with load(cfg) as (engine, proc, base, audit), torch.inference_mode():
        heads, hashes = heads_for(engine, cfg, args.run, [step])
        items = capture(engine, Questions(rows, proc, base), heads, step)
        score_nll(engine.model, items, VARIANTS, audit, args.plain)
        audit.update(memory=memory_snapshot(torch.device("cuda")))
    answers = audit_loss(items, args.selection.parent / "answers.csv")
    boxes = validation_boxes(rows, args.annotations, args.scenes)
    spatial, maps = spatial_scores(items, boxes)
    result = summarize_diagnostics(answers, spatial)
    result.update(selected=step, head_sha256=hashes, audit=audit)
    write_csv(args.output / "changes.csv", answers)
    write_csv(args.output / "spatial.csv", spatial)
    atomic_json(args.output / "maps.json", maps)
    atomic_json(args.output / "summary.json", result)
    stamp("checked native answers", len(answers), "spatial", len(spatial))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT)
    p.add_argument("--run", type=Path, default=Path("artifacts/feedback/run"))
    p.add_argument("--selection", type=Path, default=Path("artifacts/feedback/dev/summary.json"))
    p.add_argument("--scenes", type=Path, default=Path("artifacts/feedback/sceneGraphs.zip"))
    p.add_argument(
        "--annotations",
        type=Path,
        default=Path("artifacts/datasets/gqa_100k/annotations/val_balanced_questions.json"),
    )
    p.add_argument("--output", type=Path, default=Path("artifacts/feedback/diagnostics"))
    p.add_argument("--plain", action="store_true")
    options = p.parse_args()
    run(configuration(options.config), options)
