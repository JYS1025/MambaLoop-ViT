"""One fresh model/adapter initialization per experiment process."""

import hashlib
import importlib.metadata
import json
import math
import os
import random
import subprocess
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import transformers

from .delta_execution import delta_execution
from .frozen_nf4_cache import frozen_nf4_backward_cache
from .gqa_data import file_hash
from .hybrid_precision import (
    VisionPrecisionBoundary,
    inject_shared_vision_lora,
    load_precision_model,
    precision_audit,
    select_vision_trainables,
)
from .qwen35 import LoopSpec, installed_loop

ROOT = Path(__file__).resolve().parents[2]
CASES = {
    "P0": ("original", 1, True),
    "P1": ("naive", 3, True),
    "P2": ("fixed", 3, True),
    "P3": ("scalar", 3, True),
    "P4": ("lstm", 3, True),
    "F0": ("original", 1, False),
    "F1": ("naive", 3, False),
    "F2": ("fixed", 3, False),
    "F3": ("lstm", 3, False),
}
DEFAULTS = {
    "model_path": "artifacts/checkpoints/Qwen3.5-2B",
    "train_manifest": "artifacts/gqa_pilot/train.jsonl",
    "dev_manifest": "artifacts/gqa_pilot/dev.jsonl",
    "dataset_kind": "gqa",
    "seed": 42,
    "epochs": 1,
    "gradient_accumulation": 8,
    "num_workers": 2,
    "pin_memory": True,
    "image_resolution": 384,
    "max_answer_tokens": 32,
    "max_nonimage_tokens": 256,
    "max_new_tokens": 32,
    "prompt_suffix": "\nAnswer with a short answer phrase only, without explanation.",
    "start": 12,
    "stop": 16,
    "gate_width": 128,
    "gate_bias": -2.0,
    "lora_rank": 8,
    "lora_alpha": 16,
    "lora_lr": 3e-5,
    "gate_lr": 1e-4,
    "scalar_lr": 1e-3,
    "betas": [0.9, 0.95],
    "weight_decay": 0.01,
    "gradient_clip": 1.0,
    "warmup_ratio": 0.03,
    "eval_interval": 250,
    "eval_loss_samples": 256,
    "save_interval": 250,
    "keep_checkpoints": 3,
    "deterministic": True,
    "checkpoint_vision": True,
    "checkpoint_decoder": True,
    "delta_backend": "reference",
    "torch_num_threads": 8,
    "gpu_memory_fraction": 0.8,
    "dev_accuracy_samples_seen": [],
    "independent_images": False,
    "cache_frozen_nf4_backward": False,
    "parallel_examples": 1,
}


def load_config(path):
    raw = json.loads(Path(path).read_text())
    if set(raw) - DEFAULTS.keys():
        raise ValueError(f"Unknown config keys: {set(raw) - DEFAULTS.keys()}")
    config = {**DEFAULTS, **raw}
    for key in ["model_path", "train_manifest", "dev_manifest"]:
        config[key] = str((ROOT / config[key]).resolve())
    positive = [
        "epochs",
        "gradient_accumulation",
        "image_resolution",
        "max_answer_tokens",
        "max_nonimage_tokens",
        "max_new_tokens",
        "gate_width",
        "lora_rank",
        "lora_alpha",
        "save_interval",
        "keep_checkpoints",
        "eval_loss_samples",
        "torch_num_threads",
    ]
    if any(type(config[k]) is not int or config[k] < 1 for k in positive):
        raise ValueError("Positive integer budgets required")
    if config["num_workers"] < 0 or config["eval_interval"] < 0:
        raise ValueError("Nonnegative workers/evaluation interval required")
    if any(
        type(config[k]) is not bool
        for k in [
            "checkpoint_vision",
            "checkpoint_decoder",
            "independent_images",
            "cache_frozen_nf4_backward",
        ]
    ):
        raise ValueError("Checkpoint settings must be booleans")
    if config["delta_backend"] not in {"reference", "stack"}:
        raise ValueError("Unsupported DeltaNet execution backend")
    if type(config["parallel_examples"]) is not int or config["parallel_examples"] not in {1, 2}:
        raise ValueError("Parallel examples must be 1 or 2")
    if not 0 < config["gpu_memory_fraction"] <= 1:
        raise ValueError("GPU memory fraction must be in (0,1]")
    if (
        not isinstance(config["dev_accuracy_samples_seen"], list)
        or any(type(n) is not int or n < 1 for n in config["dev_accuracy_samples_seen"])
        or config["dev_accuracy_samples_seen"] != sorted(set(config["dev_accuracy_samples_seen"]))
    ):
        raise ValueError("Development accuracy milestones must be increasing positive sample counts")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32 - 202:
        raise ValueError("Seed must be an integer in [0, 2**32-202)")
    if any(
        not math.isfinite(config[k])
        for k in ["lora_lr", "gate_lr", "scalar_lr", "gate_bias", "weight_decay", "gradient_clip"]
    ):
        raise ValueError("Non-finite numerical setting")
    if len(config["betas"]) != 2 or any(not 0 <= b < 1 for b in config["betas"]):
        raise ValueError("AdamW requires two beta values in [0,1)")
    if config["dataset_kind"] not in {"gqa", "synthetic_debug"}:
        raise ValueError("Dataset kind must be gqa or explicitly synthetic_debug")
    if not 0 <= config["warmup_ratio"] < 1 or not 0 <= config["start"] < config["stop"]:
        raise ValueError("Invalid warmup or shared interval")
    if any(config[k] <= 0 for k in ["lora_lr", "gate_lr", "scalar_lr", "gradient_clip"]):
        raise ValueError("Positive learning rates/gradient clip required")
    return config


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure(config):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = config["deterministic"]
    torch.use_deterministic_algorithms(config["deterministic"])
    torch.set_num_threads(config["torch_num_threads"])
    seed_all(config["seed"])


def parameter_hash(parameters):
    digest = hashlib.sha256()
    for name, parameter in sorted(parameters.items()):
        tensor = parameter.detach().cpu().contiguous()
        digest.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}".encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def environment():
    lock = json.loads((ROOT / "upstream.lock.json").read_text())
    commit = subprocess.check_output(
        ["git", "-C", str(ROOT / "third_party/transformers"), "rev-parse", "HEAD"], text=True
    ).strip()
    if (
        commit != lock["transformers"]["commit"]
        or transformers.__version__ != lock["transformers"]["version"]
    ):
        raise ValueError("Transformers differs from upstream.lock.json")
    return {
        "transformers_commit": commit,
        "versions": {
            name: str(importlib.metadata.version(name))
            for name in ["torch", "transformers", "peft", "bitsandbytes"]
        },
        "source_sha256": {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
    }


@contextmanager
def runtime(config, case):
    if not torch.cuda.is_available():
        raise RuntimeError("The NF4/FP32 VLM runner requires CUDA")
    if config["parallel_examples"] > 1 and case != "P1":
        raise ValueError("Concurrent microbatch-one execution is validated for Naive P1 only")
    configure(config)
    torch.cuda.set_per_process_memory_fraction(config["gpu_memory_fraction"])
    metadata = environment()
    lock = json.loads((ROOT / "upstream.lock.json").read_text())["checkpoint"]
    provenance_path = Path(config["model_path"]) / "research_provenance.json"
    provenance = json.loads(provenance_path.read_text())
    if provenance["repo"] != lock["repository"] or provenance["revision"] != lock["revision"]:
        raise ValueError("Model provenance differs from upstream.lock.json")
    model = load_precision_model(config["model_path"], quantize_decoder=True, vision_dtype=torch.float32)
    audit = precision_audit(model)
    if audit["vision_parameter_dtypes"] != ["torch.float32"] or not audit["quantized_language_linear_count"]:
        raise AssertionError("Wrong hybrid precision")
    method, loops, use_lora = CASES[case]
    targets = []
    seed_all(config["seed"] + 101)
    if use_lora:
        targets = inject_shared_vision_lora(
            model.model.visual,
            start=config["start"],
            stop=config["stop"],
            rank=config["lora_rank"],
            alpha=config["lora_alpha"],
        )
    initial_lora = parameter_hash({n: p for n, p in model.model.visual.named_parameters() if ".lora_" in n})
    seed_all(config["seed"] + 202)
    spec = LoopSpec(
        method,
        loops,
        config["start"],
        config["stop"],
        config["gate_width"],
        config["gate_bias"],
        checkpoint_vision=config["checkpoint_vision"],
        independent_images=config["independent_images"],
    )
    with installed_loop(model, spec) as wrapper, delta_execution(config["delta_backend"]):
        model.model.visual = VisionPrecisionBoundary(wrapper)
        parameters = select_vision_trainables(model, wrapper) if use_lora else {}
        if not use_lora:
            model.requires_grad_(False)
        if any(p.dtype != torch.float32 for p in parameters.values()):
            raise AssertionError("Trainable parameters must remain FP32")
        metadata.update(
            model_provenance_sha256=file_hash(provenance_path),
            model_repo=provenance["repo"],
            model_revision=provenance["revision"],
            initial_lora_sha256=initial_lora,
            initial_trainable_sha256=parameter_hash(parameters),
            initial_gate_sha256=parameter_hash(dict(wrapper.gate.state_dict()))
            if wrapper.gate is not None
            else None,
            lora_targets=targets,
            trainable_parameters=sum(p.numel() for p in parameters.values()),
            precision_audit=audit,
            precision={"decoder_storage": "NF4", "decoder_compute": "BF16", "vision": "FP32", "tf32": False},
        )
        if config["checkpoint_decoder"]:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_disable()
        metadata["execution"] = {
            key: config[key]
            for key in [
                "checkpoint_vision",
                "checkpoint_decoder",
                "delta_backend",
                "torch_num_threads",
                "independent_images",
                "cache_frozen_nf4_backward",
                "parallel_examples",
            ]
        }
        seed_all(config["seed"])
        try:
            with frozen_nf4_backward_cache(model, enabled=config["cache_frozen_nf4_backward"]):
                yield model, wrapper, parameters, metadata
        finally:
            model.gradient_checkpointing_disable()
