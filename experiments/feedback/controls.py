"""Package the fixed placement control and the second pair of heads alongside the main adapters."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from looped_vision.gqa_data import file_hash
from looped_vision.model_runtime import parameter_hash
from looped_vision.trainer import atomic_json

from .data import configuration
from .entry import PLAN, STEPS
from .evaluate import selection
from .portable import unpack

EXTRA = ("entry", "direct43", "loop43")
FORMAT = "visual-feedback-controls-v1"


def originals(root):
    cfg = configuration()
    primary = json.loads((root / "run/identity.json").read_text())
    second = configuration(Path(__file__).with_name("seed43.json"))
    if second != {**cfg, "seed": 43, "milestones": [STEPS]}:
        raise ValueError("Wrong second initialization")
    other = root / "seed43"
    if selection(other / "dev/summary.json", second, other / "run", require_all=True) != STEPS:
        raise ValueError("Different stopping point")
    pair = other / "run" / f"heads_{STEPS:06d}.pt"
    entry = root / "entry/run/latest.pt"
    fixed = torch.load(entry, map_location="cpu", weights_only=True)
    repeated = torch.load(pair, map_location="cpu", weights_only=True)
    expected = {
        **primary,
        "until": STEPS,
        "entry_sha256": file_hash(PLAN.with_name("entry.py")),
        "plan_sha256": file_hash(PLAN),
    }
    if fixed["identity"] != expected or fixed["seen"] != STEPS:
        raise ValueError("Unrecognized input control")
    second_initial = repeated["identity"]["initial"]
    if (
        second_initial == primary["initial"]
        or repeated["seen"] != STEPS
        or repeated["identity"] != {**primary, "config": second, "initial": second_initial}
    ):
        raise ValueError("Unrecognized repeated training")
    tensors = {"entry." + k: v for k, v in fixed["head"].items()}
    for key, v in repeated["heads"].items():
        name, field = key.split(".", 1)
        tensors[name + "43." + field] = v
    return tensors, {"entry": file_hash(entry), "seed43": file_hash(pair)}


def check_tensors(tensors):
    if {k.split(".", 1)[0] for k in tensors} != set(EXTRA):
        raise ValueError("Incomplete auxiliary head set")
    if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in tensors.values()):
        raise ValueError("Expected finite FP32 weights")


def export(root, output):
    meta, _ = unpack(root / "adapters")
    if meta["selected"] != STEPS or meta["selection_sha256"] != file_hash(root / "dev/summary.json"):
        raise ValueError("Mismatched base adapters")
    tensors, source = originals(root)
    check_tensors(tensors)
    output.mkdir(exist_ok=False, parents=True)
    for name in ("Apache-2.0.txt", "visual_feedback.safetensors", "config.json", "README.md"):
        shutil.copyfile(root / "adapters" / name, output / name)
    path = output / "controls.safetensors"
    save_file(tensors, path, metadata={"format": FORMAT})
    manifest = {
        "format": FORMAT,
        "primary": file_hash(output / "config.json"),
        "selected": STEPS,
        "source": source,
        "weights": file_hash(path),
        "parameters": parameter_hash(tensors),
    }
    atomic_json(output / "controls.json", manifest)
    with (output / "README.md").open("a") as stream:
        stream.write(
            "\n## Additional controls\n\nUse `--arm entry` for the one-pass input correction. "
            "Use `--arm direct43` or `--arm loop43` for the second head initialization. "
            "Use `--arm suite` for all six paths. These options require the project code "
            "with the control loader. The files contain no base language weights.\n"
        )
    return manifest


def packed(folder):
    info = json.loads((folder / "controls.json").read_text())
    path = folder / "controls.safetensors"
    if (
        info["format"] != FORMAT
        or info["primary"] != file_hash(folder / "config.json")
        or info["selected"] != STEPS
        or info["weights"] != file_hash(path)
    ):
        raise ValueError("Unrecognized or damaged control package")
    values = load_file(path, device="cpu")
    check_tensors(values)
    if parameter_hash(values) != info["parameters"]:
        raise ValueError("Control weights changed")
    return values


def attach(engine, cfg, names, tensors):
    models = {}
    for name in names:
        if name not in EXTRA:
            continue
        head = engine.new_head(cfg)
        prefix = name + "."
        head.load_state_dict({k[len(prefix) :]: v for k, v in tensors.items() if k.startswith(prefix)})
        models[name] = head.requires_grad_(False).eval()
    return models


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("artifacts/feedback"))
    p.add_argument("--output", type=Path, default=Path("artifacts/feedback/suite"))
    opts = p.parse_args()
    print(export(opts.root, opts.output))
