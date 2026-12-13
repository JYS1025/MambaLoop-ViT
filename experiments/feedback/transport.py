"""Hold attention or MLP contributions at their first-pass values in a frozen window.

This development-only diagnostic is isolated from the training and public inference
paths. See transport_plan.md. The unmodified branch must reproduce Qwen exactly.
"""

import argparse
import csv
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
from .readout_stats import soft_auc
from .runtime import Questions, load
from .transport_stats import PATHS, SEEDS, STAGES, WINDOW, name, transport_summary
from .view_study import score_answers

PLAN = Path(__file__).with_name("transport_plan.md")


def window_pass(blocks, window, metadata, h, path="normal", anchor=None):
    """Follow the frozen Qwen3.5 pre-norm residuals and retain *branch outputs*, not states."""
    depth = window.stop - window.start
    if path not in PATHS or (path != "normal" and (anchor is None or len(anchor) != depth)):
        raise ValueError("Need the original contributions for the entire window")
    hold_a = path in ("hold_attn", "hold_both")
    hold_m = path in ("hold_mlp", "hold_both")
    states = [h]
    used = []
    for j in range(depth):
        block = blocks[window.start + j]
        attn = anchor[j][0] if hold_a else block.attn(block.norm1(h), **metadata)
        middle = h + attn
        mlp = anchor[j][1] if hold_m else block.mlp(block.norm2(middle))
        h = middle + mlp
        used.append((attn, mlp))
        states.extend((middle, h))
    return states, used


def support(gate):
    if gate.ndim != 2 or gate.shape[1] != 1 or not len(gate) or len(gate) % 4:
        raise ValueError("Expected scalar gates in complete 2x2 groups")
    pick = gate.flatten().argsort(descending=True, stable=True)[: len(gate) // 4]
    mask = torch.zeros_like(gate, dtype=torch.bool)
    mask[pick] = True
    return mask


def spill(blocks, window, metadata, original, anchor, corrected, gate):
    """Perturb only the marked spatial positions. Check isolation with held attention."""
    marked = support(gate)
    start = torch.where(marked, corrected, original[0])
    native, _ = window_pass(blocks, window, metadata, start)
    local, _ = window_pass(blocks, window, metadata, start, "hold_attn", anchor)
    blocked = []
    ratios = []
    for fixed, y, y0 in zip(local, native, original, strict=True):
        blocked.append(torch.where(marked, 0, fixed - y0).abs().max())
        energy = (y - y0).square().sum(-1, keepdim=True).double()
        if energy.shape != marked.shape:
            raise ValueError("Different grids")
        ratios.append(torch.where(marked, 0, energy).sum() / energy.sum())
    if float(torch.stack(blocked).max()) != 0:
        raise ValueError("Patch mixing persisted with all attention responses fixed")
    values = torch.stack(ratios)
    if not torch.isfinite(values).all() or float(values[0]) != 0:
        raise ValueError("Invalid sparse input")
    return values.tolist()


def continue_to_merger(engine, seen, states):
    tower = engine.vision
    end = run_blocks(tower.blocks, states[-1], seen.metadata, engine.window.stop, len(tower.blocks))
    return [*states, end, tower.merger(end)]


def relative_changes(branch, reference):
    changes = [
        (y - y0).norm(dim=-1) / y0.norm(dim=-1).clamp_min(1e-12)
        for y, y0 in zip(branch, reference, strict=True)
    ]
    return torch.stack(changes[:-1]).cpu(), changes[-1].cpu()


def measure(engine, heads, dataset):
    items = []
    blocks = engine.vision.blocks
    window = engine.window
    if (window.start, window.stop) != (12, 20):
        raise ValueError("Expected the 12–19 repeated window")
    for j, sample in enumerate(DataLoader(dataset, batch_size=None, num_workers=2)):
        row = dataset.records[j]
        if row["id"] != sample["id"] or row["source_split"] != "val" or "labels" in sample["prompt"]:
            raise ValueError("This check is for development only")
        grid = tuple(sample["profile"]["image_grid_thw"][0])
        seen = engine.observe(sample["prompt"]["pixel_values"].cuda(), grid)
        orig, anchor = window_pass(blocks, window, seen.metadata, seen.entry)
        torch.testing.assert_close(orig[-1], seen.first, atol=0, rtol=0)
        ref = continue_to_merger(engine, seen, orig)
        ids = sample["question_ids"].cuda()
        words = engine.model.model.get_input_embeddings()(ids).float()
        scale = seen.entry.square().mean(-1, keepdim=True).sqrt()
        features, maps, energy = {}, {}, {}
        for seed, head in heads.items():
            shift, logits = head(seen.entry, seen.first, words)
            corrected = seen.entry + scale * shift
            ratios = spill(blocks, window, seen.metadata, orig, anchor, corrected, logits.sigmoid())
            for step, ratio in zip(WINDOW, ratios, strict=True):
                energy[f"s{seed}_spill_{step}"] = ratio
            for path in PATHS:
                key = name(seed, path)
                states, _ = window_pass(blocks, window, seen.metadata, corrected, path, anchor)
                branch = continue_to_merger(engine, seen, states)
                if path == "normal":
                    expected = engine.merge(seen, ids, head, "loop")[0]
                    torch.testing.assert_close(branch[-1], expected, atol=0, rtol=0)
                if branch[-1].dtype != torch.float32:
                    raise ValueError("Vision precision changed")
                features[key] = branch[-1].bfloat16().cpu()
                maps[key] = relative_changes(branch, ref)
        items.append(
            {
                "question_id": row["id"],
                "image_id": row["image_id"],
                "prompt": cpu_text(sample["prompt"]),
                "full": cpu_text(sample["full"]),
                "features": features,
                "grid": grid,
                "maps": maps,
                "energy": energy,
            }
        )
        if (j + 1) % 100 == 0:
            stamp("transport", j + 1)
    return items


def spatial(items, masks):
    scores = []
    for item in items:
        qid = item["question_id"]
        truth = patch_targets(masks[qid], *item["grid"][1:])
        if truth is None:
            continue
        fine = truth.double().flatten()
        coarse = fine.reshape(-1, 4).mean(-1)
        row = {"question_id": qid, "image_id": item["image_id"]}
        for key, (patch, merge) in item["maps"].items():
            for field, score in zip(STAGES, (*patch, merge), strict=True):
                w = coarse if field == "merger" else fine
                prefix = key + "_" + field
                row[prefix + "_gap"] = foreground_delta(score, w)
                row[prefix + "_auc"] = soft_auc(score.numpy(), w.numpy())
                row[prefix + "_mean"] = float(score.double().mean())
        scores.append(row)
    return scores


def previous(root, answers):
    for seed in SEEDS:
        prior = root if seed == 42 else root / ("seed" + str(seed))
        prefix = name(seed, "normal")
        with (prior / "dev/answers.csv").open() as f:
            for a, b in zip(answers, csv.DictReader(f), strict=True):
                if a["question_id"] != b["question_id"] or a["image_id"] != b["image_id"]:
                    raise ValueError("Changed inputs")
                if any(a[prefix + key] != int(b["loop" + key]) for key in ("_tokens", "_correct")):
                    raise ValueError("Normal answers changed")
                if abs(a[prefix + "_nll"] - float(b["loop_nll"])) > 2e-6:
                    raise ValueError("Normal loss changed")


def run(args):
    cfg = configuration()
    rows = records(cfg, "dev")
    args.output.mkdir(exist_ok=False, parents=True)
    weights = {}
    with load(cfg) as (engine, proc, base, audit), torch.inference_mode():
        heads = {}
        for seed in SEEDS:
            folder = args.root if seed == 42 else args.root / "seed43"
            setting = cfg if seed == 42 else configuration(Path(__file__).with_name("seed43.json"))
            step = selection(folder / "dev/summary.json", setting, folder / "run", require_all=True)
            if step != 24000:
                raise ValueError("Different stopping point")
            modules, info = heads_for(engine, setting, folder / "run", [step])
            heads[seed], weights[str(seed)] = modules[tag(step, "loop")], info[step]
        ds = Questions(rows, proc, base)
        items = measure(engine, heads, ds)
        audit["normal_exact"] = len(SEEDS) * len(items)
        audit["isolated"] = len(SEEDS) * len(items)
        score_features(engine.model, items, audit, False)
        names = tuple(name(s, k) for s in SEEDS for k in PATHS)
        answers = score_answers(items, ds, engine, base, audit, False, names=names)
        for a, item in zip(answers, items, strict=True):
            a.update(item["energy"])
        previous(args.root, answers)
        audit["memory"] = memory_snapshot(torch.device("cuda"))
    maps = spatial(items, validation_boxes(rows, args.annotations, args.scenes))
    report = transport_summary(answers, maps)
    report.update(plan_sha256=file_hash(PLAN), heads=weights, audit=audit)
    write_csv(args.output / "answers.csv", answers)
    write_csv(args.output / "spatial.csv", maps)
    atomic_json(args.output / "summary.json", report)
    stamp("complete", len(answers), "development questions", len(maps), "valid masks")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("artifacts/feedback"))
    p.add_argument("--scenes", type=Path, default=Path("artifacts/feedback/sceneGraphs.zip"))
    p.add_argument(
        "--annotations",
        type=Path,
        default=Path("artifacts/datasets/gqa_100k/annotations/val_balanced_questions.json"),
    )
    p.add_argument("--output", type=Path, default=Path("artifacts/feedback/transport"))
    run(p.parse_args())
