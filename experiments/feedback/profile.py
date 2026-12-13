"""Measure one-question costs with independent uncached image encodes for each method."""

import argparse
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

from looped_vision.trainer import atomic_json
from looped_vision.training import memory_snapshot

from . import inference
from .data import DEFAULT, configuration, records
from .evaluate import heads_for, selection, tag, write_csv
from .runtime import Questions, cuda_batch, load
from .train import ARMS


def dense_ops(module, output):
    """Two scalar ops per multiply-add, including each active LoRA projection."""
    if isinstance(module, nn.Linear):
        return 2 * output.numel() * module.in_features
    if isinstance(module, nn.Conv3d):
        return 2 * output.numel() * module.weight[0].numel()
    return 0


@contextmanager
def count_linears(*modules):
    handles = []
    measurements = []
    seen = set()

    def observe(module, args, output):
        measurements.append(dense_ops(module, output))

    try:
        for root in modules:
            if root is None:
                continue
            for layer in root.modules():
                if isinstance(layer, (nn.Linear, nn.Conv3d)) and id(layer) not in seen:
                    seen.add(id(layer))
                    handles.append(layer.register_forward_hook(observe))
        yield measurements
    finally:
        for hook in handles:
            hook.remove()


def synchronized_ms(call):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = call()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0, result


def describe(samples, names):
    out = {}
    for field in names:
        v = np.array([r[field] for r in samples])
        out[field] = {
            "mean": float(v.mean()),
            "median": float(np.median(v)),
            "p90": float(np.percentile(v, 90)),
        }
    return out


def benchmark(engine, dataset, heads, args, cap, *, runner=inference, prior=None, flops="vision_gflop"):
    """Time independent image encodes, rotating the first method after each example."""
    paths = ("base", *heads)
    counts = {}
    rows = []
    nblocks = len(engine.vision.blocks)
    extra = engine.window.stop - engine.window.start
    d = engine.vision.config.hidden_size
    for j in range(-args.warmup, args.limit):
        # Warm with the end of dev. Time the first examples in manifest order.
        item = dataset[j]
        prompt = cuda_batch(item["prompt"])
        q = item["question_ids"].cuda()
        grid = tuple(item["profile"]["image_grid_thw"][0])
        pixels = prompt["pixel_values"]
        n, m = len(pixels), len(q)
        if "labels" in prompt or n != grid[1] * grid[2]:
            raise ValueError("Bad timing inputs")
        offset = j % len(paths)
        for arm in paths[offset:] + paths[:offset]:
            head = heads.get(arm)
            forward = partial(runner.encode, engine, head, arm, q, grid, pixels)
            visits = nblocks + (extra if arm.endswith("loop") else 0)
            key = (arm, n, m)
            if key not in counts:
                with count_linears(engine.vision, head) as numbers:
                    forward()
                # Dense QK and AV products in the ViT and word attention.
                score_ops = 4 * n * n * d * visits
                if head is not None:
                    score_ops += 4 * n * m * getattr(head, "proposal", head).width
                counts[key] = (sum(numbers) + score_ops) / 1e9
            vision = [synchronized_ms(forward)[0] for _ in range(args.repetitions)]
            elapsed, tokens = synchronized_ms(partial(runner.generate, engine, head, arm, q, prompt, cap))
            if prior is not None:
                ref = prior[item["id"]]
                inference.check_decoding(
                    dataset.processor.tokenizer, tokens, arm, dataset.records[j]["answer"], ref
                )
            if j >= 0:
                rows.append(
                    {
                        "question_id": item["id"],
                        "image_id": dataset.records[j]["image_id"],
                        "model": arm,
                        "patches": n,
                        "words": m,
                        "blocks": visits,
                        flops: counts[key],
                        "vision_ms": float(np.median(vision)),
                        "generation_ms": elapsed,
                        "answer_tokens": len(tokens),
                    }
                )
        if (j + 1) % 16 == 0:
            print("timing", j + 1, "of", args.limit, flush=True)
    return rows


def run(cfg, args):
    if min(args.limit, args.warmup, args.repetitions) < 1 or args.limit + args.warmup > 1000:
        raise ValueError("Expected nonempty, disjoint warmup and timed sets")
    step = selection(args.selection, cfg, args.run)
    samples = records(cfg, "dev")
    args.output.mkdir(exist_ok=False, parents=True)
    with load(cfg) as (engine, proc, base, audit), torch.inference_mode():
        heads, hashes = heads_for(engine, cfg, args.run, [step])
        ds = Questions(samples, proc, base)
        selected = {arm: heads[tag(step, arm)] for arm in ARMS}
        rows = benchmark(engine, ds, selected, args, base["max_new_tokens"])
        audit.update(device=torch.cuda.get_device_name(0), memory=memory_snapshot(torch.device("cuda")))
    summary = {
        name: describe(
            [r for r in rows if r["model"] == name],
            ("vision_ms", "generation_ms", "vision_gflop", "answer_tokens"),
        )
        for name in ["base", *ARMS]
    }
    write_csv(args.output / "timings.csv", rows)
    atomic_json(
        args.output / "summary.json",
        {
            "models": summary,
            "selected": step,
            "heads": hashes,
            "questions": args.limit,
            "audit": audit,
            "warmup": args.warmup,
            "vision_repetitions": args.repetitions,
            "notes": "Median of synchronized vision runs per question with cached geometry. Generation includes a fresh vision pass, uses native greedy decoding, and excludes preprocessing. GFLOP includes active dense layers, convolution, attention products and LoRA. Excludes elementwise operations, normalization and the decoder.",
        },
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT)
    p.add_argument("--run", type=Path, default=Path("artifacts/feedback/run"))
    p.add_argument("--selection", type=Path, default=Path("artifacts/feedback/dev/summary.json"))
    p.add_argument("--output", type=Path, default=Path("artifacts/feedback/cost"))
    p.add_argument("--limit", type=int, default=64)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--repetitions", type=int, default=3)
    args = p.parse_args()
    run(configuration(args.config), args)
