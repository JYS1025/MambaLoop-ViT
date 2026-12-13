"""Add four trained FP32 candidate gates to a portable frozen adapter bundle."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from experiments.feedback.controls import packed as check_controls
from experiments.feedback.portable import unpack
from looped_vision.gqa_data import file_hash
from looped_vision.model_runtime import parameter_hash
from looped_vision.trainer import atomic_json

from .model import CONFIG, METHODS, MLP_WIDTH, new_head
from .statistics import HEADS
from .train import END, ROOT, settings, sources

FORMAT = "qwen35-candidate-acceptance-v1"


def validate(values):
    if {k.split(".", 1)[0] for k in values} != set(HEADS):
        raise ValueError("Incorrect candidate heads")
    if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in values.values()):
        raise ValueError("Expected finite FP32 gate weights")


def weights(folder):
    meta = json.loads((folder / "acceptance.json").read_text())
    file = folder / "acceptance.safetensors"
    if (
        meta["format"] != FORMAT
        or meta["primary"] != file_hash(folder / "config.json")
        or meta["weights"] != file_hash(file)
        or meta["config"] != CONFIG
        or meta["mlp_width"] != MLP_WIDTH
        or meta["seen"] != END
    ):
        raise ValueError("Wrong or damaged adapter bundle")
    state = load_file(file, device="cpu")
    validate(state)
    if parameter_hash(state) != meta["parameters"]:
        raise ValueError("Mismatched weights")
    return meta, state


def export(root, primary, output):
    base, _ = unpack(primary)
    check_controls(primary)
    audit = json.loads((root / "dev/summary.json").read_text())
    if base["selected"] != END or not audit["audit"]["unchanged"]:
        raise ValueError("Unexpected feedback model")
    packed = {}
    kernels = []
    for kind in METHODS:
        file = root / kind / "heads.pt"
        state = torch.load(file, map_location="cpu", weights_only=True)
        ident = state["identity"]
        if (
            ident["kind"] != kind
            or ident["base"]["base_adapter_sha256"] != base["groups"]["vision"]
            or ident["config"]["base_sha256"] != base["base_sha256"]
            or any(ident["config"][k] != v for k, v in base["feedback"].items())
            or ident["code"] != sources()
            or state["seen"] != END
            or file_hash(file) != audit["heads"][kind]
        ):
            raise ValueError("Different checkpoints used for scoring and export")
        kernels.append(ident["runtime"])
        packed.update({kind + "_" + k: v for k, v in state["heads"].items()})
    if kernels[0] != kernels[1]:
        raise ValueError("Runtime differs between methods")
    validate(packed)
    output.mkdir(parents=True, exist_ok=False)
    for name in (
        "config.json",
        "visual_feedback.safetensors",
        "controls.safetensors",
        "controls.json",
        "Apache-2.0.txt",
        "README.md",
    ):
        shutil.copyfile(primary / name, output / name)
    path = output / "acceptance.safetensors"
    save_file(packed, path, metadata={"format": FORMAT})
    info = {
        "format": FORMAT,
        "primary": file_hash(output / "config.json"),
        "weights": file_hash(path),
        "parameters": parameter_hash(packed),
        "source": audit["heads"],
        "seen": END,
        "config": CONFIG,
        "mlp_width": MLP_WIDTH,
        "runtime": kernels[0],
    }
    atomic_json(output / "acceptance.json", info)
    with (output / "README.md").open("a") as f:
        f.write(
            "\n## Candidate acceptance gates\n\nRun the pinned optional kernel setup in "
            "experiments/bimamba/README.md first. Use the project source and your separate "
            "Qwen3.5-2B directory. For example, given this folder at suite/\n\n"
            "    python -m experiments.bimamba.inference image.jpg 'What is on the table?' "
            "--bundle suite --arm bimamba_loop\n\n"
            "The other trained candidates are mlp_direct, mlp_loop and bimamba_direct. "
            "Use --arm all to include the three original seed-42 references. "
            "No optimizer or image is included. The base model and primary adapters "
            "carry the license and attribution above. These are research checkpoints.\n"
        )
    weights(output)
    return info


def attach(engine, folder, names):
    chosen = [arm for arm in names if arm in HEADS]
    if not chosen:
        return {}
    info, state = weights(folder)
    if any(arm.startswith("bimamba_") for arm in chosen) and info["runtime"] != settings():
        raise ValueError("Official kernel version or precision changed")
    result = {}
    for arm in chosen:
        head = new_head(engine, arm.split("_", 1)[0])
        prefix = arm + "."
        head.load_state_dict({k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)})
        result[arm] = head.requires_grad_(False).eval()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--primary", type=Path, default=Path("artifacts/feedback/suite"))
    p.add_argument("--output", type=Path, default=ROOT / "suite")
    args = p.parse_args()
    print(export(args.root, args.primary, args.output))
