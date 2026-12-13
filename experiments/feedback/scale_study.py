"""Exploratory scale feedback at a constant number of tokens after block 12.

The higher density prefix uses the source RGB image. Both Fixed and Guided
receive that information. Only the latter needs to run the 12--19 window twice.
See scale_plan.md for the two equally expensive mean/rotated controls.
"""

import time

import torch
from PIL import Image

from .data import configuration
from .encoder import run_blocks
from .evaluate import (
    grouped_images,
    scoring_item,
    stamp,
)
from .runtime import Seen
from .spatial_feedback import Layout, finish, summary
from .statistics_gqa import SCALES, STRENGTHS
from .view_study import options
from .view_study import run as run_study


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
    items = {}
    checks = set()
    for j, (index, r, item, grid, fresh) in enumerate(grouped_images(ds)):
        if fresh:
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
        items[index] = scoring_item(r, item, features, pixels=pixels)
        if (j + 1) % 500 == 0:
            stamp("two scales", j + 1, "seconds", round(time.monotonic() - before, 1))
    audit.update(vision_grid_checks=len(checks), vision_seconds=time.monotonic() - before)
    return [items[i] for i in range(len(ds))], {}


def run(cfg, args):
    run_study(cfg, args, scale_encoder=encode)


if __name__ == "__main__":
    args = options(__doc__, "scales")
    run(configuration(args.config), args)
