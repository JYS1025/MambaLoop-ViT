"""Reuse the frozen NF4/FP32 + PiSSA runtime, adding only an FP32 GRU gate."""

from contextlib import contextmanager
from pathlib import Path

import torch

from experiments.window_spectral.runtime import gpu_lock
from experiments.window_spectral.runtime import runtime as reference_runtime
from looped_vision import model_runtime
from looped_vision.gqa_data import file_hash
from looped_vision.hybrid_precision import VisionPrecisionBoundary, select_vision_trainables
from looped_vision.trainer import preserved_rng

from .encoder import GRULoopedQwen35Vision, GRULoopSpec

__all__ = ["gpu_lock", "runtime"]


@contextmanager
def runtime(config, *, before_adapter=None):
    reference = {key: value for key, value in config.items() if key != "gate"}
    with reference_runtime(reference, before_adapter=before_adapter) as (
        model,
        reference_wrapper,
        _reference_parameters,
        reference_metadata,
    ):
        base, loop, gate = config["training"], config["loop"], config["gate"]
        previous_boundary = model.model.visual
        with preserved_rng():
            model_runtime.seed_all(base["seed"] + 202)
            wrapper = GRULoopedQwen35Vision(
                reference_wrapper.original,
                GRULoopSpec(
                    loops=loop["loops"],
                    start=loop["start"],
                    stop=loop["stop"],
                    gate_width=gate["width"],
                    gate_bias=gate["bias"],
                    gru_update_bias=gate["update_bias"],
                    checkpoint_vision=base["checkpoint_vision"],
                    independent_images=base["independent_images"],
                ),
            )
        model.model.visual = VisionPrecisionBoundary(wrapper)
        try:
            parameters = select_vision_trainables(model, wrapper)
            if any(parameter.dtype != torch.float32 for parameter in parameters.values()):
                raise AssertionError("GRU and LoRA trainables must remain FP32")
            gate_parameters = {name: p for name, p in parameters.items() if name.startswith("gate.")}
            metadata = {
                **reference_metadata,
                "gru_extension_source_sha256": {
                    path.name: file_hash(path) for path in sorted(Path(__file__).parent.glob("*.py"))
                },
                "initial_lora_sha256": reference_metadata["initial_trainable_sha256"],
                "initial_gate_sha256": model_runtime.parameter_hash(gate_parameters),
                "initial_trainable_sha256": model_runtime.parameter_hash(parameters),
                "trainable_parameters": sum(p.numel() for p in parameters.values()),
                "gate_parameters": sum(p.numel() for p in gate_parameters.values()),
                "gate": dict(gate),
            }
            yield model, wrapper, parameters, metadata
        finally:
            model.model.visual = previous_boundary
