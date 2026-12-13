"""Compare every evaluation prompt and pixel to the annotation-free, single-image API."""

import argparse
from pathlib import Path

import torch
from transformers import AutoProcessor

from looped_vision.gqa_data import file_hash
from looped_vision.trainer import atomic_json, read_checkpoint

from .data import configuration, records
from .inference import inputs
from .runtime import Questions


def audit(rows, proc, base):
    ds = Questions(rows, proc, base)
    fields = None
    shapes = set()
    for index, row in enumerate(rows):
        sample = ds[index]
        # The public function never sees the full example or answer.
        prompt, ids = inputs(proc, base, row["image"], row["question"])
        if not torch.equal(ids, sample["question_ids"]) or "labels" in prompt:
            raise ValueError("Question embeddings or prompt leakage")
        if fields is None:
            fields = list(prompt)
        if prompt.keys() != sample["prompt"].keys() or list(prompt) != fields:
            raise ValueError("Missing prompt fields")
        for name, t in prompt.items():
            if not torch.equal(t, sample["prompt"][name]):
                raise ValueError(f"Different {name} at position {index}")
        shapes.add(tuple(prompt["image_grid_thw"][0].tolist()))
        if (index + 1) % 1000 == 0:
            print("Verified inputs", index + 1, "of", len(ds), flush=True)
    if not fields or not shapes:
        raise ValueError("No inputs")
    return {
        "verified_prompts_and_pixels": len(rows),
        "grids": len(shapes),
        "identical": True,
        "passed_tensors": fields,
    }


def run(args):
    cfg = configuration()
    if file_hash(cfg["base_checkpoint"]) != cfg["base_sha256"]:
        raise ValueError("Incorrect adapter")
    base = read_checkpoint(cfg["base_checkpoint"])["identity"]["config"]["training"]
    proc = AutoProcessor.from_pretrained(base["model_path"], local_files_only=True)
    if args.role == "independent":
        from .replication import read

        rows = read(args.data, "a599adb5ca2cbe9f287e1c75371ad3288bb0b01302a6ffca32affe1415d928af")
    elif args.role == "reserve":
        from experiments.bimamba.evaluate import RESERVE
        from experiments.bimamba.prepare import read_reserve

        rows = read_reserve(args.data, RESERVE)
    else:
        rows = records(cfg, args.role)
    result = audit(rows, proc, base)
    print(result)
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        atomic_json(args.output, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("dev", "final", "independent", "reserve"))
    p.add_argument("--data", type=Path, help="Required for independent and reserve splits")
    p.add_argument("--output", type=Path)
    opts = p.parse_args()
    if not opts.data and opts.role in ("independent", "reserve"):
        p.error("--data is required for these validation images")
    run(opts)
