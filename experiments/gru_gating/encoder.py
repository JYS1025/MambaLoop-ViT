"""GRU extension of the verified Qwen3.5 vision replay and geometry path."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from looped_vision.qwen35 import LoopedQwen35Vision, LoopSpec

from .gate import TokenGRUGate


@dataclass(frozen=True)
class GRULoopSpec(LoopSpec):
    method: str = "gru"
    gru_update_bias: float = 1.0

    def validate(self, depth):
        if self.method != "gru":
            raise ValueError("GRULoopSpec requires method='gru'")
        if any(type(value) is not int for value in (self.loops, self.start, self.stop)):
            raise ValueError("Loop count and block indices must be integers")
        LoopSpec(method="naive", loops=self.loops, start=self.start, stop=self.stop).validate(depth)


class GRULoopedQwen35Vision(LoopedQwen35Vision):
    def __init__(self, original, spec: GRULoopSpec):
        if not isinstance(spec, GRULoopSpec):
            raise TypeError("Expected GRULoopSpec")
        # The inherited forward calls self.gate between full shared-group
        # executions, with separate local state per image and per forward.
        super().__init__(original, spec)
        self.gate = TokenGRUGate(
            original.config.hidden_size, spec.gate_width, spec.gate_bias, spec.gru_update_bias
        ).to(device=original.device, dtype=torch.float32)


@contextmanager
def installed_gru_loop(model, spec):
    original = model.model.visual
    if isinstance(original, LoopedQwen35Vision):
        raise TypeError("A loop adapter is already installed")
    model.requires_grad_(False)
    wrapper = GRULoopedQwen35Vision(original, spec)
    model.model.visual = wrapper
    try:
        yield wrapper
    finally:
        model.model.visual = original
