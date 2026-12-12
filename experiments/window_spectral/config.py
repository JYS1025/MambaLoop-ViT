"""Separate, strict experiment configuration; legacy training code is unchanged."""

import json
import math
import tempfile
from pathlib import Path

from looped_vision import model_runtime

ROOT = model_runtime.ROOT


def load_config(path):
    raw = json.loads(Path(path).read_text())
    required = {"base_config", "loop", "adapter"}
    if not required <= raw.keys() or raw.keys() - (required | {"overrides", "train_limit"}):
        raise ValueError("Invalid window/spectral experiment keys")
    loop = raw["loop"]
    if set(loop) != {"start", "stop", "loops"} or any(type(v) is not int for v in loop.values()):
        raise ValueError("Loop requires integer start/stop/loops")
    if not 0 <= loop["start"] < loop["stop"] or loop["loops"] < 1:
        raise ValueError("Invalid loop interval/count")
    adapter = raw["adapter"]
    if set(adapter) != {"scope", "initialization", "rank", "alpha", "init_cache"}:
        raise ValueError("Invalid adapter keys")
    if adapter["scope"] not in {"all_attention_mlp", "all_attention", "shared_attention"}:
        raise ValueError("Invalid adapter scope")
    if adapter["initialization"] not in {"zero", "pissa"}:
        raise ValueError("Invalid adapter initialization")
    if type(adapter["rank"]) is not int or adapter["rank"] < 1:
        raise ValueError("Positive integer rank required")
    if (
        type(adapter["alpha"]) not in {int, float}
        or not math.isfinite(adapter["alpha"])
        or adapter["alpha"] <= 0
    ):
        raise ValueError("Positive finite alpha required")
    if (adapter["initialization"] == "pissa") != isinstance(adapter["init_cache"], str):
        raise ValueError("PiSSA requires an artifact path; zero initialization requires null")
    limit = raw.get("train_limit")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("train_limit must be a positive integer or null")
    base = json.loads((ROOT / raw["base_config"]).read_text())
    overrides = raw.get("overrides", {})
    if set(overrides) - model_runtime.DEFAULTS.keys():
        raise ValueError("Unknown base training overrides")
    if set(overrides) & {"start", "stop", "lora_rank", "lora_alpha"}:
        raise ValueError("Set loop and adapter settings in their respective sections")
    base.update(overrides)
    base.update(
        start=loop["start"], stop=loop["stop"], lora_rank=adapter["rank"], lora_alpha=adapter["alpha"]
    )
    # Reuse every existing base-config validation without editing its schema.
    with tempfile.TemporaryDirectory() as directory:
        temporary = Path(directory) / "config.json"
        temporary.write_text(json.dumps(base))
        training = model_runtime.load_config(temporary)
    if training["parallel_examples"] != 1:
        raise ValueError("Use microbatch-one sequential execution until this extension is profiled")
    return {
        "schema_version": 1,
        "training": training,
        "loop": dict(loop),
        "adapter": {
            **adapter,
            "init_cache": str((ROOT / adapter["init_cache"]).resolve())
            if adapter["init_cache"] is not None
            else None,
        },
        "train_limit": limit,
    }
