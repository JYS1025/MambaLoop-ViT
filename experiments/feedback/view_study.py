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

from looped_vision.gqa_data import file_hash, object_hash
from looped_vision.trainer import atomic_json
from looped_vision.training import memory_snapshot

from .data import DEFAULT, configuration, records
from .diagnose import alternatives
from .evaluate import (
    grouped_images,
    heads_for,
    score_answers,
    score_features,
    scoring_item,
    selection,
    stamp,
    tag,
    write_csv,
)
from .runtime import Questions, load
from .spatial_feedback import Layout, finish, second_pass, summary
from .statistics_gqa import CANDIDATES, SCALES, VIEWS, select_strength, select_view, summarize_views

PLAN = Path(__file__).with_name("spatial_plan.md")


def encode(engine, ds, head, chosen, audit):
    before = time.monotonic()
    tokens = [
        ds.processor.tokenizer(r["question"], add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        for r in ds.records
    ]
    others = alternatives(ds.records, list(map(len, tokens))) if chosen else None
    seen = {}
    checked = set()
    items = {}
    for k, (i, r, question, grid, fresh) in enumerate(grouped_images(ds)):
        if not torch.equal(tokens[i], question["question_ids"]):
            raise ValueError("Question tokenizer mismatch")
        if fresh:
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
        items[i] = scoring_item(r, question, features, pixels=cpu_pixels if chosen else None)
        if (k + 1) % 500 == 0:
            stamp("spatial feedback", k + 1, "seconds", round(time.monotonic() - before))
    audit.update(vision_grid_checks=len(checked), vision_seconds=time.monotonic() - before)
    return [items[i] for i in range(len(ds))], seen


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


def permitted(path, common, selector=select_view):
    report = json.loads(path.read_text())
    if report["role"] != "dev" or report["questions"] != 1000 or not report["improves_both"]:
        raise ValueError("Spatial variant did not qualify for held-out assessment")
    if not all(report[k] == v for k, v in common.items()) or report["chosen"] != selector(report["screen"]):
        raise ValueError("Spatial screening metadata changed")
    return report["chosen"]


def run(cfg, opts, *, scale_encoder=None):
    """Screen the spatial and two-scale controls with one fixed selection procedure."""
    multi_scale = scale_encoder is not None
    prepare = scale_encoder if multi_scale else encode
    names, choose = (SCALES, select_strength) if multi_scale else (VIEWS, select_view)
    plan = PLAN.with_name("scale_plan.md") if multi_scale else PLAN
    step = selection(opts.selection, cfg, opts.run, require_all=True)
    common = {
        "selected": step,
        "plan_sha256": file_hash(plan),
        "main_dev_sha256": file_hash(opts.selection),
        "config_sha256": object_hash(cfg),
        "head_sha256": file_hash(opts.run / f"heads_{step:06d}.pt"),
    }
    chosen = None if opts.role == "dev" else permitted(opts.dev, common, choose)
    rows = records(cfg, opts.role)
    opts.output.mkdir(parents=True, exist_ok=False)
    report = {**common, "role": opts.role}
    with load(cfg) as (engine, proc, base, audit), torch.inference_mode():
        heads, _ = heads_for(engine, cfg, opts.run, [step])
        head = heads[tag(step, "direct")]
        ds = Questions(rows, proc, base)
        if chosen is None:
            stats = {}
            items, _ = prepare(engine, ds, head, None, stats)
            score_features(engine.model, items, stats, opts.plain)
            screen = [
                {"question_id": x["question_id"], "image_id": x["image_id"], **x["losses"]} for x in items
            ]
            values = {k: float(np.mean([r[k] for r in screen])) for k in items[0]["losses"]}
            chosen = choose(values)
            report.update(screen=values, screen_audit=stats)
            write_csv(opts.output / "screen.csv", screen)
            del items
            stamp("dev spatial screen", values, "chosen", chosen)
        items, other = prepare(engine, ds, head, chosen, audit)
        score_features(engine.model, items, audit, opts.plain)
        answers = score_answers(items, ds, engine, base, audit, opts.plain, names=names)
        if other:
            for row in answers:
                row["other_question_id"] = other[row["question_id"]]
        if opts.role == "dev":
            key = "guided_" + chosen if multi_scale else chosen
            check_dev(answers, opts.selection.parent / "answers.csv", screen, key)
            if multi_scale:
                for row, v in zip(answers, screen, strict=True):
                    if abs(row["fixed_nll"] - v["fixed_" + chosen]) > 2e-6:
                        raise ValueError("Fixed control prediction changed")
        else:
            report["scale_dev_sha256" if multi_scale else "spatial_dev_sha256"] = file_hash(opts.dev)
        report.update(summarize_views(answers, names=names))
        audit.update(memory=memory_snapshot(torch.device("cuda")))
    report.update(chosen=chosen, audit=audit)
    write_csv(opts.output / "answers.csv", answers)
    atomic_json(opts.output / "summary.json", report)
    stamp("completed", report["by_model"], "improves both", report["improves_both"])


def options(description, study):
    arg = argparse.ArgumentParser(description=description)
    arg.add_argument("--config", type=Path, default=DEFAULT)
    arg.add_argument("--output", type=Path, required=True)
    arg.add_argument("--run", type=Path, default=Path("artifacts/feedback/run"))
    arg.add_argument("--role", choices=["dev", "final"], default="dev")
    arg.add_argument("--selection", type=Path, default=Path("artifacts/feedback/dev/summary.json"))
    arg.add_argument("--dev", type=Path, default=Path(f"artifacts/feedback/{study}_dev/summary.json"))
    arg.add_argument("--plain", action="store_true")
    return arg.parse_args()


if __name__ == "__main__":
    args = options(__doc__, "views")
    run(configuration(args.config), args)
