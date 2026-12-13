"""Compare fixed-budget spatial feedback to the same one-pass Direct model.

Use the development NLL screen in spatial_plan.md. This is a separate exploratory
study. It cannot change the checkpoint, decoder or reported main comparison.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from looped_vision.gqa_data import file_hash, object_hash
from looped_vision.trainer import atomic_json
from looped_vision.training import memory_snapshot

from .data import DEFAULT, configuration, records
from .decode import FrozenDecoder
from .diagnose import alternatives
from .evaluate import by_length, cpu_text, heads_for, score_features, selection, stamp, tag, write_csv
from .runtime import Questions, cuda_batch, load
from .spatial_feedback import Layout, finish, second_pass, summary
from .statistics_gqa import CANDIDATES, VIEWS, select_view, summarize_views

PLAN = Path(__file__).with_name("spatial_plan.md")


def encode(engine, ds, head, chosen, audit):
    before = time.monotonic()
    order = sorted(range(len(ds)), key=lambda j: ds.records[j]["image_id"])
    tokens = [
        ds.processor.tokenizer(r["question"], add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        for r in ds.records
    ]
    others = alternatives(ds.records, list(map(len, tokens))) if chosen else None
    seen = {}
    previous = None
    checked = set()
    items = {}
    for k, question in enumerate(DataLoader(ds, batch_size=None, sampler=order, num_workers=2)):
        i = order[k]
        r = ds.records[i]
        im = r["image_id"]
        grid = tuple(question["profile"]["image_grid_thw"][0])
        if (
            r["id"] != question["id"]
            or not torch.equal(tokens[i], question["question_ids"])
            or "labels" in question["prompt"]
        ):
            raise ValueError("Unexpected data or label in the generation prompt")
        if previous != im:
            previous = im
            cpu_pixels = question["prompt"]["pixel_values"].clone()
            pixels = cpu_pixels.cuda()
            observed = engine.observe(pixels, grid)
        q = tokens[i].cuda()
        state, gate = summary(engine, observed, head, q)
        ref = finish(engine, state, observed)
        if grid not in checked:
            layer = Layout(*grid[1:], engine.vision.config.patch_size)
            torch.testing.assert_close(pixels, layer.pixels(layer.image(pixels)), rtol=0, atol=0)
            torch.testing.assert_close(ref, engine.merge(observed, q, head, "direct")[0], rtol=0, atol=0)
            last, mix, _ = second_pass(engine, head, pixels, grid, q, state, gate, 0.0)
            for out in (last, mix):
                torch.testing.assert_close(out, state, atol=0, rtol=0)
            checked.add(grid)
        features = {"direct": ref.bfloat16().cpu()}
        if chosen is None:
            for a in sorted({p[0] for p in CANDIDATES.values()}):
                outputs = second_pass(engine, head, pixels, grid, q, state, gate, a)
                for name, (strength, rule) in CANDIDATES.items():
                    if strength == a:
                        features[name] = finish(engine, outputs[rule], outputs[-1]).bfloat16().cpu()
        else:
            a, rule = CANDIDATES[chosen]
            _, wrong = summary(engine, observed, head, tokens[others[i]].cuda())
            for name, controller in [("guided", gate), ("other", wrong), ("center", gate)]:
                outputs = second_pass(
                    engine, head, pixels, grid, q, state, controller, a, center=name == "center"
                )
                features[name] = finish(engine, outputs[rule], outputs[-1]).bfloat16().cpu()
            seen[r["id"]] = ds.records[others[i]]["id"]
        items[i] = {
            "question_id": r["id"],
            "image_id": im,
            "full": cpu_text(question["full"]),
            "features": features,
        }
        if chosen:
            items[i].update(prompt=cpu_text(question["prompt"]), pixels=cpu_pixels)
        if (k + 1) % 500 == 0:
            stamp("spatial feedback", k + 1, "seconds", round(time.monotonic() - before))
    audit.update(vision_grid_checks=len(checked), vision_seconds=time.monotonic() - before)
    return [items[i] for i in range(len(ds))], seen


def native_tokens(engine, prompt, pixels, feature, cap):
    """Substitute the evaluated visual sequence, then run unmodified greedy generation."""
    used = []

    def substitute(_module, _args, result):
        if result.pooler_output.shape != feature.shape:
            raise ValueError("Merger layout changed")
        used.append(True)
        result.pooler_output = feature.to(result.pooler_output.dtype)
        return result

    if "labels" in prompt:
        raise ValueError("No teacher forcing in greedy decoding")
    handle = engine.model.model.visual.register_forward_hook(substitute)
    try:
        result = engine.model.generate(
            **prompt, pixel_values=pixels.cuda(), do_sample=False, max_new_tokens=cap, use_cache=True
        )
    finally:
        handle.remove()
    if len(used) != 1:
        raise ValueError("Expected exactly one call to the visual interface")
    return result[0, prompt["input_ids"].shape[1] :].tolist()


def score_answers(items, ds, engine, base, audit, plain, names=VIEWS):
    before = time.monotonic()
    targets = {r["id"]: r["answer"] for r in ds.records}
    sources = {r["id"]: r for r in ds.records}
    shapes = set()
    checked = fallback = 0
    decoder = None if plain else FrozenDecoder(engine.model, greedy=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, item in enumerate(by_length(items, "prompt")):
            data = cuda_batch(item["prompt"])
            n = data["input_ids"].shape[-1]
            fresh = n not in shapes
            shapes.add(n)
            if decoder is not None:
                decoder.prepare(data)
            qid = item["question_id"]
            row = {"question_id": qid, "image_id": item["image_id"]}
            for j, k in enumerate(names):
                f = item["features"][k].cuda()
                ids = None if plain else decoder.apply(f)
                if ids is None or (fresh and j == len(shapes) % len(names)) or i % 100 == 0:
                    if "pixels" in item:
                        pixels = item["pixels"]
                    else:
                        # In large image-disjoint evaluations keep only the projected
                        # features. Reconstruct native prompts for the audited calls.
                        from .inference import inputs

                        r = sources[qid]
                        raw, _ = inputs(ds.processor, base, r["image"], r["question"])
                        if not torch.equal(raw["input_ids"], item["prompt"]["input_ids"]):
                            raise ValueError("Native prompt changed")
                        pixels = raw["pixel_values"]
                    expected = native_tokens(engine, data, pixels, f, base["max_new_tokens"])
                    if ids is not None:
                        if ids != expected:
                            raise ValueError("Inconsistent greedy decoding")
                        checked += 1
                    elif not plain:
                        fallback += 1
                    ids = expected
                guess = ds.processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
                row[k + "_correct"] = int(guess == targets[qid])
                row[k + "_nll"] = item["losses"][k]
                row[k + "_tokens"] = len(ids)
            item["row"] = row
            if (i + 1) % 500 == 0:
                stamp("spatial greedy", i + 1, "seconds", round(time.monotonic() - before))
    audit.update(
        greedy_seconds=time.monotonic() - before,
        prompt_lengths=len(shapes),
        greedy_checks=checked,
        prefix_fallbacks=fallback,
    )
    return [item["row"] for item in items]


def check_dev(answers, reference, screen, chosen):
    with reference.open() as stream:
        ref = list(csv.DictReader(stream))
    for a, b, c in zip(answers, ref, screen, strict=True):
        if (
            a["question_id"] != b["question_id"]
            or a["question_id"] != c["question_id"]
            or a["direct_correct"] != int(b["direct_correct"])
            or a["direct_tokens"] != int(b["direct_tokens"])
            or abs(a["direct_nll"] - float(b["direct_nll"])) > 2e-6
            or abs(a["guided_nll"] - c[chosen]) > 2e-6
        ):
            raise ValueError("The reference or selected validation prediction changed")


def permitted(path, common):
    report = json.loads(path.read_text())
    if report["role"] != "dev" or report["questions"] != 1000 or not report["improves_both"]:
        raise ValueError("Spatial variant did not qualify for held-out assessment")
    if not all(report[k] == v for k, v in common.items()) or report["chosen"] != select_view(
        report["screen"]
    ):
        raise ValueError("Spatial screening metadata changed")
    return report["chosen"]


def run(cfg, opts):
    step = selection(opts.selection, cfg, opts.run, require_all=True)
    common = {
        "selected": step,
        "plan_sha256": file_hash(PLAN),
        "main_dev_sha256": file_hash(opts.selection),
        "config_sha256": object_hash(cfg),
        "head_sha256": file_hash(opts.run / f"heads_{step:06d}.pt"),
    }
    chosen = None if opts.role == "dev" else permitted(opts.dev, common)
    rows = records(cfg, opts.role)
    opts.output.mkdir(parents=True, exist_ok=False)
    report = {**common, "role": opts.role}
    with load(cfg) as (engine, proc, base, audit), torch.inference_mode():
        heads, _ = heads_for(engine, cfg, opts.run, [step])
        head = heads[tag(step, "direct")]
        ds = Questions(rows, proc, base)
        if chosen is None:
            stats = {}
            items, _ = encode(engine, ds, head, None, stats)
            score_features(engine.model, items, stats, opts.plain)
            screen = [
                {"question_id": x["question_id"], "image_id": x["image_id"], **x["losses"]} for x in items
            ]
            values = {k: float(np.mean([r[k] for r in screen])) for k in ("direct", *CANDIDATES)}
            chosen = select_view(values)
            report.update(screen=values, screen_audit=stats)
            write_csv(opts.output / "screen.csv", screen)
            del items
            stamp("dev spatial screen", values, "chosen", chosen)
        items, other = encode(engine, ds, head, chosen, audit)
        score_features(engine.model, items, audit, opts.plain)
        answers = score_answers(items, ds, engine, base, audit, opts.plain)
        for row in answers:
            row["other_question_id"] = other[row["question_id"]]
        if opts.role == "dev":
            check_dev(answers, opts.selection.parent / "answers.csv", screen, chosen)
        else:
            report["spatial_dev_sha256"] = file_hash(opts.dev)
        report.update(summarize_views(answers))
        audit.update(memory=memory_snapshot(torch.device("cuda")))
    report.update(chosen=chosen, audit=audit)
    write_csv(opts.output / "answers.csv", answers)
    atomic_json(opts.output / "summary.json", report)
    stamp("completed", report["by_model"], "improves both", report["improves_both"])


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--config", type=Path, default=DEFAULT)
    arg.add_argument("--output", type=Path, required=True)
    arg.add_argument("--run", type=Path, default=Path("artifacts/feedback/run"))
    arg.add_argument("--role", choices=["dev", "final"], default="dev")
    arg.add_argument("--selection", type=Path, default=Path("artifacts/feedback/dev/summary.json"))
    arg.add_argument("--dev", type=Path, default=Path("artifacts/feedback/views_dev/summary.json"))
    arg.add_argument("--plain", action="store_true")
    options = arg.parse_args()
    run(configuration(options.config), options)
