"""Timing and round-trip checks on the same 64 development questions for all seven variants."""

import argparse
import csv
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch

from experiments.feedback.data import configuration, records
from experiments.feedback.evaluate import stamp, write_csv
from experiments.feedback.portable import DEFAULT_MODEL, open_bundle
from experiments.feedback.profile import count_linears, describe, synchronized_ms
from experiments.feedback.runtime import Questions, cuda_batch, load
from looped_vision.gqa_data import file_hash, object_hash
from looped_vision.model_runtime import parameter_hash
from looped_vision.trainer import atomic_json
from looped_vision.training import memory_snapshot

from .evaluate import fitted
from .inference import encode, generate
from .portable import attach
from .statistics import NAMES
from .train import ROOT

MEASURES = ("vision_ms", "generation_ms", "vision_gflop_partial", "answer_tokens")


def check(item, expected, engine, proc, base, heads, arm):
    ids = item["question_ids"].cuda()
    prompt = cuda_batch(item["prompt"])
    grid = tuple(item["profile"]["image_grid_thw"][0])
    head = heads.get(arm)
    merged = encode(engine, head, arm, ids, grid, prompt["pixel_values"])
    if merged.dtype != torch.float32 or "labels" in prompt:
        raise ValueError("Expected FP32 and a prompt without labels")
    tokens = generate(engine, head, arm, ids, prompt, base["max_new_tokens"])
    guess = proc.tokenizer.decode(tokens, skip_special_tokens=True).strip()
    if len(tokens) != int(expected[arm + "_tokens"]) or int(guess == expected["answer"]) != int(
        expected[arm + "_correct"]
    ):
        raise ValueError("Native generation changed")
    return {"merged": parameter_hash({"features": merged}), "tokens": object_hash(tokens)}


def signatures(engine, proc, base, heads, data, prior):
    ds = Questions(data[:16], proc, base)
    out = {}
    for i, r in enumerate(ds.records):
        item = ds[i]
        src = dict(prior[r["id"]], answer=r["answer"])
        if item["id"] != r["id"] or r["image_id"] != src["image_id"]:
            raise ValueError("Different evaluation row")
        out[r["id"]] = {a: check(item, src, engine, proc, base, heads, a) for a in NAMES}
    return out


def benchmark(engine, proc, base, heads, data, prior, args):
    counts = {}
    ds = Questions(data, proc, base)
    nblocks = len(engine.vision.blocks)
    extra = engine.window.stop - engine.window.start
    d = engine.vision.config.hidden_size
    rows = []
    for i in range(-args.warmup, args.limit):
        item = ds[i]
        q = item["question_ids"].cuda()
        prompt = cuda_batch(item["prompt"])
        pixels = prompt["pixel_values"]
        grid = tuple(item["profile"]["image_grid_thw"][0])
        n, m = len(pixels), len(q)
        if "labels" in prompt or n != grid[1] * grid[2]:
            raise ValueError("Expected valid inference inputs")
        offset = i % len(NAMES)
        for arm in NAMES[offset:] + NAMES[:offset]:
            head = heads.get(arm)
            visits = nblocks + (extra if arm.endswith("loop") else 0)
            forward = partial(encode, engine, head, arm, q, grid, pixels)
            key = (arm, n, m)
            if key not in counts:
                with count_linears(engine.vision, head) as numbers:
                    forward()
                ops = 4 * n * n * d * visits
                if head is not None:
                    # Visual-to-word attention in the shared width-128 proposal.
                    ops += 4 * n * m * 128
                counts[key] = (sum(numbers) + ops) / 1e9
            times = [synchronized_ms(forward)[0] for _ in range(args.repetitions)]
            ms, tokens = synchronized_ms(
                partial(generate, engine, head, arm, q, prompt, base["max_new_tokens"])
            )
            guess = proc.tokenizer.decode(tokens, skip_special_tokens=True).strip()
            ref = prior[item["id"]]
            if len(tokens) != int(ref[arm + "_tokens"]) or (
                int(guess == ds.records[i]["answer"]) != int(ref[arm + "_correct"])
            ):
                raise ValueError("Evaluation differs from generation")
            if i >= 0:
                rows.append(
                    {
                        "question_id": item["id"],
                        "image_id": ds.records[i]["image_id"],
                        "model": arm,
                        "patches": n,
                        "words": m,
                        "blocks": visits,
                        "vision_gflop_partial": counts[key],
                        "vision_ms": float(np.median(times)),
                        "generation_ms": ms,
                        "answer_tokens": len(tokens),
                    }
                )
        if (i + 1) % 16 == 0:
            stamp("profile", i + 1, "of", args.limit)
    return rows


def run(args):
    if min(args.warmup, args.limit, args.repetitions) < 1 or args.limit + args.warmup > 1000:
        raise ValueError("Invalid timing parameters")
    cfg = configuration()
    data = records(cfg, "dev")
    with (args.root / "dev/answers.csv").open() as stream:
        prior = {r["question_id"]: r for r in csv.DictReader(stream)}
    out = args.root / "cost"
    if args.bundle:
        old = json.loads((out / "verification.json").read_text())
        with open_bundle(args.bundle, args.model_path) as (eng, proc, base, heads), torch.inference_mode():
            heads.update(attach(eng, args.bundle, NAMES))
            measured = signatures(eng, proc, base, heads, data, prior)
        if measured != old["records"]:
            raise ValueError("FP32 features or greedy tokens changed after export")
        old.update(verified=True, file_sha256=file_hash(args.bundle / "acceptance.safetensors"))
        atomic_json(out / "verification.json", old)
        stamp("Verified", len(measured) * len(NAMES), "embedding and token signatures")
        return
    out.mkdir(exist_ok=False, parents=True)
    with load(cfg) as (engine, proc, base, audit), torch.inference_mode():
        original, additional, sources = fitted(engine, args.root, cfg)
        heads = {**original, **additional}
        measured = signatures(engine, proc, base, heads, data, prior)
        atomic_json(out / "verification.json", {"records": measured, "verified": False})
        rows = benchmark(engine, proc, base, heads, data, prior, args)
        audit.update(device=torch.cuda.get_device_name(0), memory=memory_snapshot(torch.device("cuda")))
    report = {arm: describe([r for r in rows if r["model"] == arm], MEASURES) for arm in NAMES}
    write_csv(out / "timings.csv", rows)
    atomic_json(
        out / "summary.json",
        {
            "models": report,
            "heads": sources,
            "questions": args.limit,
            "warmup": args.warmup,
            "vision_repetitions": args.repetitions,
            "audit": audit,
            "notes": "Geometry cached. Fresh image features per call. Median of synchronized vision runs. "
            "Generation includes one image encode and excludes input processing. Partial GFLOP "
            "counts dense layers, patch convolution, LoRA, vision and question attention matmuls. "
            "It excludes SSD, the Mamba depthwise convolution, elementwise work and decoder.",
        },
    )
    stamp("Median vision ms", {k: round(v["vision_ms"]["median"], 3) for k, v in report.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--limit", type=int, default=64)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--bundle", type=Path, help="Validate an export against a completed benchmark")
    p.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    run(p.parse_args())
