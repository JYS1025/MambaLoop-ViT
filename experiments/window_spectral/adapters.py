"""Official PEFT full-SVD PiSSA with a portable, verified initialization artifact.

PiSSA changes the frozen matrix to W_res = W - s B0 A0. Saving trained A/B
alone and loading them onto W would be incorrect. The initialization artifact
stores A0/B0 so W_res can be reconstructed without repeating the SVD.
"""

import importlib.metadata
import math
import os
import tempfile
from pathlib import Path

import torch
from torch import nn

from looped_vision.gqa_data import file_hash
from looped_vision.model_runtime import parameter_hash


def target_names(vision, scope, start, stop):
    if not 0 <= start < stop <= len(vision.blocks):
        raise ValueError("Invalid recurrent interval")
    if scope not in {"all_attention_mlp", "all_attention", "shared_attention"}:
        raise ValueError("Unknown adapter scope")
    indices = range(start, stop) if scope == "shared_attention" else range(len(vision.blocks))
    suffixes = ["attn.qkv", "attn.proj"]
    if scope == "all_attention_mlp":
        suffixes += ["mlp.linear_fc1", "mlp.linear_fc2"]
    return [f"blocks.{i}.{suffix}" for i in indices for suffix in suffixes]


def _adapter_tensors(vision, targets):
    return {
        f"{name}.{factor}": getattr(vision.get_submodule(name), factor)["default"].weight
        for name in targets
        for factor in ["lora_A", "lora_B"]
    }


def _residual_tensors(vision, targets):
    return {name: vision.get_submodule(name).get_base_layer().weight for name in targets}


def inject_adapters(vision, *, scope, start, stop, rank, alpha, initialization, cache_path=None):
    """Keep shared block identities and FP32 storage; return provenance and checks.

    The full, non-randomized SVD is PEFT's ``init_lora_weights='pissa'``.
    Initialization artifacts are independent of loop location for a full-tower scope.
    An incompatible artifact fails closed rather than silently reinitializing.
    """
    from peft import LoraConfig, inject_adapter_in_model

    if initialization not in {"zero", "pissa"}:
        raise ValueError("Initialization must be zero or pissa")
    if type(rank) is not int or rank < 1 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Positive rank and alpha required")
    if any(hasattr(module, "lora_A") for module in vision.modules()):
        raise ValueError("Adapters already installed")
    targets = target_names(vision, scope, start, stop)
    originals = {}
    for name in targets:
        linear = vision.get_submodule(name)
        if type(linear) is not nn.Linear or linear.weight.dtype != torch.float32:
            raise TypeError(f"Expected an unquantized FP32 vision linear: {name}")
        if rank > min(linear.weight.shape):
            raise ValueError(f"Rank exceeds matrix dimensions: {name}")
        originals[name] = linear.weight.detach().cpu().clone()
    identity = {
        "format_version": 1,
        "initialization": initialization,
        "rank": rank,
        "alpha": alpha,
        "targets": targets,
        "original_weights_sha256": parameter_hash(originals),
        "peft_version": importlib.metadata.version("peft"),
        "torch_version": str(torch.__version__),
        "vision_dtype": "torch.float32",
        "svd": "full_nonrandomized" if initialization == "pissa" else None,
    }
    cache = None
    path = Path(cache_path) if cache_path is not None else None
    if initialization == "pissa" and path is None:
        raise ValueError("PiSSA requires a persistent initialization artifact")
    if initialization == "zero" and path is not None:
        raise ValueError("Zero initialization does not use a PiSSA artifact")
    if path is not None and path.exists():
        cache = torch.load(path, map_location="cpu", weights_only=True)
        if cache.get("identity") != identity:
            raise ValueError("PiSSA initialization artifact is incompatible with these base weights/settings")
        if cache.get("adapter_sha256") != parameter_hash(cache["adapters"]):
            raise ValueError("PiSSA initialization artifact adapter checksum mismatch")

    block_ids = tuple(id(block) for block in vision.blocks)
    adapted = inject_adapter_in_model(
        LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=0.0,
            bias="none",
            target_modules=targets,
            init_lora_weights="pissa" if initialization == "pissa" and cache is None else True,
        ),
        vision,
    )
    if adapted is not vision or tuple(id(block) for block in vision.blocks) != block_ids:
        raise AssertionError("Injection replaced a shared vision block")
    actual = {name for name, layer in vision.named_modules() if hasattr(layer, "lora_A")}
    if actual != set(targets):
        raise AssertionError("Adapter target mismatch")
    factors = _adapter_tensors(vision, targets)
    if cache is not None:
        if factors.keys() != cache["adapters"].keys():
            raise ValueError("PiSSA artifact factor names differ")
        with torch.no_grad():
            for name, parameter in factors.items():
                saved = cache["adapters"][name]
                if saved.dtype != parameter.dtype or saved.shape != parameter.shape:
                    raise ValueError(f"PiSSA artifact shape/dtype mismatch: {name}")
                parameter.copy_(saved.to(parameter.device))
            for name in targets:
                layer = vision.get_submodule(name)
                # Match the precise FP32 operation order in PEFT pissa_init.
                delta = (layer.scaling["default"] * layer.lora_B["default"].weight) @ (
                    layer.lora_A["default"].weight
                )
                layer.get_base_layer().weight.sub_(delta)

    checks = []
    with torch.no_grad():
        for name in targets:
            layer = vision.get_submodule(name)
            residual = layer.get_base_layer().weight
            original = originals[name].to(residual.device)
            delta = (layer.scaling["default"] * layer.lora_B["default"].weight) @ (
                layer.lora_A["default"].weight
            )
            effective = residual + delta
            if not all(torch.isfinite(t).all() for t in [residual, delta, effective]):
                raise FloatingPointError(f"Nonfinite initialized weights: {name}")
            torch.testing.assert_close(effective, original, rtol=2e-5, atol=2e-7)
            checks.append(
                {
                    "target": name,
                    "max_weight_abs_error": float((effective - original).abs().max()),
                    "relative_weight_error": float(
                        (effective - original).norm() / original.norm().clamp_min(1e-12)
                    ),
                    "principal_energy_fraction": float(
                        delta.double().square().sum() / original.double().square().sum()
                    )
                    if initialization == "pissa"
                    else 0.0,
                }
            )
    residual_hash = parameter_hash(_residual_tensors(vision, targets))
    if cache is not None and cache.get("residual_sha256") != residual_hash:
        raise ValueError(
            "Reconstructed PiSSA residual differs; do not load trained A/B onto a different base"
        )
    if path is not None and cache is None:
        cache = {
            "identity": identity,
            "adapters": {n: p.detach().cpu().clone() for n, p in factors.items()},
            "adapter_sha256": parameter_hash(factors),
            "residual_sha256": residual_hash,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as stream:
                temporary = Path(stream.name)
                torch.save(cache, stream)
                stream.flush()
                os.fsync(stream.fileno())
            # Do not replace another initialization artifact, even in a race.
            os.link(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return {
        "identity": identity,
        "targets": targets,
        "initial_adapter_sha256": parameter_hash(factors),
        "residual_sha256": residual_hash,
        "init_artifact_sha256": file_hash(path) if path is not None else None,
        "function_preservation": checks,
        "note": "Restore the initialization artifact/residual before loading trained PiSSA A/B; keep adapters active."
        if initialization == "pissa"
        else "Standard zero-B LoRA; the base matrix is unchanged.",
    }
