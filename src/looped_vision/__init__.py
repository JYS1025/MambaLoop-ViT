"""Shared-block vision recurrence with explicit experimental controls."""

from .gates import TokenLSTMGate
from .qwen35 import LoopedQwen35Vision, LoopSpec, installed_loop

__all__ = ["LoopSpec", "LoopedQwen35Vision", "TokenLSTMGate", "installed_loop"]
