"""Compare exact FP32 image embeddings and greedy tokens before and after export."""

import argparse
import csv
import json
from pathlib import Path

import torch

from looped_vision.gqa_data import file_hash, object_hash
from looped_vision.model_runtime import parameter_hash
from looped_vision.trainer import atomic_json

from .controls import EXTRA
from .data import DEFAULT, configuration, records
from .entry import Entry
from .evaluate import selection
from .inference import generate, inputs
from .portable import DEFAULT_MODEL
from .predict import selected_model
from .runtime import cuda_batch


def check(cfg, args):
    step = selection(args.selection, cfg, args.run, require_all=True)
    if args.bundle:
        meta = json.loads((args.bundle / "config.json").read_text())
        if meta["selected"] != step or meta["selection_sha256"] != file_hash(args.selection):
            raise ValueError("Wrong bundle")
    rows = records(cfg, "dev")[:16]
    with (args.selection.parent / "answers.csv").open() as f:
        prior = {r["question_id"]: r for r in csv.DictReader(f)}
    results = {}
    arms = ["base", "direct", "loop"]
    if args.suite:
        arms.extend(EXTRA)
        for folder, keys in [("seed43", ("direct", "loop")), ("entry", ("entry",))]:
            with (args.run.parent / folder / "dev/answers.csv").open() as f:
                for record in csv.DictReader(f):
                    row = prior[record["question_id"]]
                    for k in keys:
                        dest = k + "43" if folder == "seed43" else k
                        for field in ("tokens", "correct"):
                            row[dest + "_" + field] = record[k + "_" + field]
    with selected_model(cfg, args, arms) as (engine, proc, base, heads), torch.inference_mode():
        for row in rows:
            key = row["id"]
            prompt, ids = inputs(proc, base, row["image"], row["question"])
            if "labels" in prompt:
                raise RuntimeError("Labels in inference")
            grid = tuple(prompt["image_grid_thw"][0].tolist())
            gpu = cuda_batch(prompt)
            observed = engine.observe(gpu["pixel_values"], grid)
            q = ids.cuda()
            results[key] = {}
            for name in arms:
                head = heads.get(name)
                arm = name.removesuffix("43")
                if arm == "entry":
                    control = Entry(engine)
                    prefix = control.observe(gpu["pixel_values"], grid)
                    v = control.merge(prefix, q, head)[0]
                else:
                    v = engine.merge(observed, q, head, arm)[0]
                tokens = generate(engine, head, arm, q, gpu)
                guess = proc.tokenizer.decode(tokens, skip_special_tokens=True).strip()
                if len(tokens) != int(prior[key][name + "_tokens"]) or int(guess == row["answer"]) != int(
                    prior[key][name + "_correct"]
                ):
                    raise ValueError("Original generation metrics changed")
                results[key][name] = {
                    "features": parameter_hash({"merged": v}),
                    "tokens": object_hash(tokens),
                }
    path = args.output
    if args.bundle:
        if json.loads(path.read_text())["records"] != results:
            raise ValueError("The portable predictions changed")
        atomic_json(
            path,
            {"records": results, "selected": step, "verified": True, "weights_sha256": meta["file_sha256"]},
        )
        print("Original and exported visual sequences and tokens match", len(results) * len(arms))
    else:
        atomic_json(path, {"records": results, "selected": step, "verified": False})
        print("Original signatures", len(results) * len(arms))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT)
    p.add_argument("--run", type=Path, default=Path("artifacts/feedback/run"))
    p.add_argument("--selection", type=Path, default=Path("artifacts/feedback/dev/summary.json"))
    p.add_argument("--bundle", type=Path)
    p.add_argument("--suite", action="store_true")
    p.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--output", type=Path)
    options = p.parse_args()
    if options.output is None:
        options.output = Path("artifacts/feedback") / (
            "suite_checks.json" if options.suite else "portable_checks.json"
        )
    check(configuration(options.config), options)
