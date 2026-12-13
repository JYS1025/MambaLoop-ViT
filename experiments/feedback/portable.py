"""Export just the FP32 vision adapters and two selected heads for single-image inference.

The public Qwen checkpoint is loaded separately. Both the initial and the
trained rank-8 factors are necessary to reconstruct PiSSA in the original
operation order. No optimizer, RNG, manifest or training examples are exported.
"""

import argparse
import json
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoProcessor

from experiments.window_spectral.runtime import gpu_lock, runtime
from looped_vision.gqa_data import file_hash, object_hash
from looped_vision.model_runtime import parameter_hash
from looped_vision.trainer import atomic_json, read_checkpoint, restore_parameters

from .data import DEFAULT, configuration
from .encoder import Window
from .evaluate import selection
from .runtime import Encoder
from .train import ARMS, source_hashes

DEFAULT_MODEL = Path("artifacts/checkpoints/Qwen3.5-2B")
FIELDS = (
    "seed",
    "image_resolution",
    "max_answer_tokens",
    "max_nonimage_tokens",
    "max_new_tokens",
    "prompt_suffix",
    "deterministic",
    "checkpoint_vision",
    "checkpoint_decoder",
    "delta_backend",
    "torch_num_threads",
    "gpu_memory_fraction",
    "independent_images",
    "cache_frozen_nf4_backward",
)
MODEL_FIELDS = ("model_repo", "model_revision", "precision", "versions", "initial_trainable_sha256")
FORMAT = "qwen35-feedback-1"


def extract(checkpoint, initial, pair):
    """Whitelist runtime settings. Never serialize the optimizer or original path fields."""
    source = checkpoint["identity"]
    old = source["config"]
    cfg = pair["identity"]["config"]
    pissa = initial["adapters"]
    groups = {"initial": pissa, "vision": checkpoint["parameters"], "heads": pair["heads"]}
    checks = {k: parameter_hash(state) for k, state in groups.items()}
    if (
        checks["initial"] != initial["adapter_sha256"]
        or checks["vision"] != pair["identity"]["base"]["base_adapter_sha256"]
    ):
        raise ValueError("Initialization or frozen adapter changed")
    base = {k: old["training"][k] for k in FIELDS}
    base["cache_frozen_nf4_backward"] = False
    meta = {
        "format": FORMAT,
        "selected": pair["seen"],
        "source": {k: source["model"][k] for k in MODEL_FIELDS},
        "training": base,
        "loop": old["loop"],
        "adapter": {k: old["adapter"][k] for k in ("scope", "initialization", "rank", "alpha")},
        "pissa": {k: initial[k] for k in ("identity", "adapter_sha256", "residual_sha256")},
        "feedback": {k: cfg[k] for k in ("start", "stop", "width", "heads", "max_relative")},
        "groups": checks,
        "base_sha256": cfg["base_sha256"],
    }
    tensors = {
        k + "." + name: t.detach().cpu().contiguous().clone()
        for k, block in groups.items()
        for name, t in block.items()
    }
    if any(v.dtype != torch.float32 or not torch.isfinite(v).all() for v in tensors.values()):
        raise ValueError("Expected finite FP32 parameters")
    return meta, tensors


def unpack(folder):
    meta = json.loads((folder / "config.json").read_text())
    weights = folder / "visual_feedback.safetensors"
    if meta["format"] != FORMAT or file_hash(weights) != meta["file_sha256"]:
        raise ValueError("Unsupported or damaged weight bundle")
    data = load_file(weights, device="cpu")
    blocks = {k: {} for k in ("initial", "vision", "heads")}
    for key, tensor in data.items():
        group, name = key.split(".", 1)
        if group not in blocks or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
            raise ValueError("Invalid adapter data")
        blocks[group][name] = tensor
    if {k: parameter_hash(v) for k, v in blocks.items()} != meta["groups"]:
        raise ValueError("Unrecognized parameter set")
    return meta, blocks


def export(cfg, folder, selected, output, *, initialization=None, require_all=True):
    step = selection(selected, cfg, folder, require_all=require_all)
    base_path = Path(cfg["base_checkpoint"])
    if file_hash(base_path) != cfg["base_sha256"]:
        raise ValueError("Incorrect base checkpoint")
    checkpoint = read_checkpoint(base_path)
    cache_path = initialization or Path(checkpoint["identity"]["config"]["adapter"]["init_cache"])
    initial = torch.load(cache_path, map_location="cpu", weights_only=True)
    pair_path = folder / f"heads_{step:06d}.pt"
    pair = torch.load(pair_path, map_location="cpu", weights_only=True)
    if (
        pair["seen"] != step
        or pair["identity"]["code"] != source_hashes()
        or pair["identity"]["config"] != cfg
    ):
        raise ValueError("Incorrect feedback checkpoint")
    meta, tensors = extract(checkpoint, initial, pair)
    meta.update(
        selection_sha256=file_hash(selected),
        heads_sha256=file_hash(pair_path),
        config_sha256=object_hash(cfg),
    )
    output.mkdir(parents=True, exist_ok=False)
    weights = output / "visual_feedback.safetensors"
    save_file(tensors, weights, metadata={"format": FORMAT})
    meta["file_sha256"] = file_hash(weights)
    atomic_json(output / "config.json", meta)
    shutil.copyfile(
        Path(__file__).resolve().parents[2] / "LICENSES/Apache-2.0.txt", output / "Apache-2.0.txt"
    )
    (output / "README.md").write_text(
        "# Qwen3.5-2B visual feedback adapters\n\n"
        "The original Qwen Team model is [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), "
        "revision `" + meta["source"]["model_revision"] + "`. See Apache-2.0.txt. "
        "The adapted files contain visual PiSSA initialization factors, vision LoRA factors "
        "fine-tuned on GQA and two additional question-conditioned heads. "
        "The backbone, training examples and optimizer are excluded.\n\n"
        "Install the pinned project environment and load the matching backbone using the project setup. "
        "Run this from the repository root with the unpacked bundle at `adapters/`.\n\n"
        '```bash\npython -m experiments.feedback.predict image.jpg "What is on the table?" --bundle adapters --arm all\n```\n\n'
        "Use `--model-path` to point to the local Qwen folder with its research_provenance.json. "
        "The original GQA manifests and training checkpoints are unnecessary for inference.\n"
    )
    unpack(output)
    return meta


@contextmanager
def open_bundle(folder, model_path=DEFAULT_MODEL):
    meta, blocks = unpack(folder)
    cfg = meta["feedback"]
    base = {**meta["training"], "model_path": str(model_path)}
    if meta["loop"]["loops"] != 1 or base["cache_frozen_nf4_backward"]:
        raise ValueError("Unsupported runtime")
    with tempfile.TemporaryDirectory(prefix="pissa-runtime-") as scratch:
        # Adapt to the existing cache API, using only locally validated tensors.
        cache = Path(scratch) / "initial.pt"
        torch.save({**meta["pissa"], "adapters": blocks["initial"]}, cache)
        run = {
            "training": base,
            "adapter": {**meta["adapter"], "init_cache": str(cache)},
            "loop": meta["loop"],
        }
        with gpu_lock(), runtime(run) as (model, wrapper, parameters, info):
            for k in MODEL_FIELDS:
                if info[k] != meta["source"][k]:
                    raise ValueError(f"Incompatible model or runtime: {k}")
            restore_parameters(parameters, blocks["vision"])
            if parameter_hash(parameters) != meta["groups"]["vision"]:
                raise ValueError("Loading the visual adapter changed a value")
            model.requires_grad_(False)
            model.eval()
            engine = Encoder(model, wrapper, Window(cfg["start"], cfg["stop"]))
            heads = {}
            for arm in ARMS:
                head = engine.new_head(cfg)
                prefix = arm + "."
                head.load_state_dict(
                    {k[len(prefix) :]: v for k, v in blocks["heads"].items() if k.startswith(prefix)}
                )
                heads[arm] = head.requires_grad_(False).eval()
            proc = AutoProcessor.from_pretrained(model_path, local_files_only=True)
            yield engine, proc, base, heads


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--run", type=Path, default=Path("artifacts/feedback/run"))
    parser.add_argument("--initialization", type=Path)
    parser.add_argument("--selection", type=Path, default=Path("artifacts/feedback/dev/summary.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/feedback/adapters"))
    args = parser.parse_args()
    record = export(
        configuration(args.config), args.run, args.selection, args.output, initialization=args.initialization
    )
    print("Exported selected heads at", record["selected"], "SHA-256", record["file_sha256"])
