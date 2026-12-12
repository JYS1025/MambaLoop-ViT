"""Adapter for the pinned Transformers Qwen3.5 vision implementation.

The preprocessing/metadata path below follows Transformers v5.22.1, commit
446a570e62b04a89ea001604ada7366baac2ea67 (Apache-2.0). The upstream clone is
retained under third_party/transformers, including its license and attribution.
Original modules are reused; no pretrained block or merger is copied.
"""

from contextlib import contextmanager
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.vision_utils import (
    get_vision_attention_seqlens,
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)

from .gates import ScalarGate, TokenLSTMGate
from .layout import image_layouts, validate_image_geometry


@dataclass(frozen=True)
class LoopSpec:
    method: str = "naive"
    loops: int = 2
    start: int = 12
    stop: int = 16
    gate_width: int = 128
    gate_bias: float = -2.0
    checkpoint_vision: bool = False
    diagnostics: bool = False
    independent_images: bool = False

    def validate(self, depth):
        if self.method not in {"original", "naive", "fixed", "scalar", "lstm"}:
            raise ValueError(f"Unknown method: {self.method}")
        if self.loops < 1 or not 0 <= self.start < self.stop <= depth:
            raise ValueError("Invalid loop count or block interval")
        if self.method == "original" and self.loops != 1:
            raise ValueError("Original baseline must use K=1")


class LoopedQwen35Vision(nn.Module):
    def __init__(self, original, spec: LoopSpec):
        super().__init__()
        spec.validate(len(original.blocks))
        self.original = original
        self.spec = spec
        self.gate = (
            TokenLSTMGate(original.config.hidden_size, spec.gate_width, spec.gate_bias).to(
                device=original.device, dtype=torch.float32
            )
            if spec.method == "lstm"
            else None
        )
        if spec.method in {"fixed", "scalar"}:
            self.gate = ScalarGate(spec.gate_bias, learnable=spec.method == "scalar").to(original.device)
        self.original.requires_grad_(False)
        self.original.eval()
        self.last_diagnostics = []

    @property
    def config(self):
        return self.original.config

    @property
    def dtype(self):
        return self.original.dtype

    @property
    def device(self):
        return self.original.device

    @property
    def spatial_merge_size(self):
        return self.original.spatial_merge_size

    @property
    def blocks(self):
        return self.original.blocks

    def train(self, mode=True):
        super().train(mode)
        self.original.eval()
        return self

    def _block(self, index, hidden, block_kwargs):
        block = self.original.blocks[index]
        if self.spec.checkpoint_vision and torch.is_grad_enabled():
            needs_gradient = hidden.requires_grad or any(p.requires_grad for p in block.parameters())
            if needs_gradient:
                return checkpoint(lambda x: block(x, **block_kwargs), hidden, use_reentrant=False)
        return block(hidden, **block_kwargs)

    def forward(self, hidden_states, grid_thw, **kwargs):
        self.last_diagnostics = []
        if self.spec.independent_images and len(grid_thw) > 1:
            grids = validate_image_geometry(grid_thw, self.spatial_merge_size, hidden_states.shape[0])
            parts = hidden_states.split([h * w for _t, h, w in grids], dim=0)
            return_dict = kwargs.get("return_dict", True)
            results = [
                self(part, grid_thw=grid_thw[index : index + 1], **{**kwargs, "return_dict": True})
                for index, part in enumerate(parts)
            ]
            result = BaseModelOutputWithPooling(
                last_hidden_state=torch.cat([r.last_hidden_state for r in results]),
                pooler_output=torch.cat([r.pooler_output for r in results]),
            )
            return result if return_dict else result.to_tuple()
        # Preserve the native K=1 path for frozen/inference equivalence. During
        # adapter training use the same manual block checkpoint policy as K>1;
        # original.eval() deliberately disables upstream automatic checkpoints.
        trainable_checkpoint = (
            self.spec.loops == 1
            and self.spec.checkpoint_vision
            and torch.is_grad_enabled()
            and any(p.requires_grad for p in self.original.parameters())
        )
        if self.spec.loops == 1 and not trainable_checkpoint:
            return self.original(hidden_states, grid_thw=grid_thw, **kwargs)
        return_dict = kwargs.pop("return_dict", True)
        if kwargs.get("output_attentions") or kwargs.get("output_hidden_states"):
            raise NotImplementedError("K>1 layer-output capture is not implemented")
        original = self.original
        interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
            grid_thw,
            num_grid_per_side=original.num_grid_per_side,
            mode=original.interpolation_mode,
            align_corners=original.interpolation_align_corners,
            spatial_merge_size=self.spatial_merge_size,
            kwargs=kwargs,
        )
        position_ids = get_vision_position_ids(grid_thw, self.spatial_merge_size, kwargs=kwargs)
        cu_seqlens, max_seqlen = get_vision_attention_seqlens(grid_thw, self.config, kwargs=kwargs)
        hidden = original.patch_embed(hidden_states)
        pos = (original.pos_embed(interp_indices) * interp_weights[:, :, None]).sum(1)
        hidden = hidden + pos.to(hidden.dtype)
        positions = original.rotary_pos_emb(hidden, position_ids)
        hidden = hidden.reshape(hidden.shape[0], -1)
        if self.gate is None:
            validate_image_geometry(grid_thw, self.spatial_merge_size, hidden.shape[0])
            layouts = []
        else:
            layouts = image_layouts(grid_thw, self.spatial_merge_size, hidden.shape[0], hidden.device)
        block_kwargs = dict(
            kwargs, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, position_embeddings=positions
        )
        for index in range(self.spec.start):
            hidden = self._block(index, hidden, block_kwargs)
        for index in range(self.spec.start, self.spec.stop):
            hidden = self._block(index, hidden, block_kwargs)
        # Per-image depth memory, local to this forward; never persisted/cached.
        states = [None] * len(layouts)
        for iteration in range(1, self.spec.loops):
            candidate = hidden
            for index in range(self.spec.start, self.spec.stop):
                candidate = self._block(index, candidate, block_kwargs)
            delta = candidate - hidden if self.gate is not None or self.spec.diagnostics else None
            if self.gate is None:
                updated = candidate
                gates = None
            else:
                native_gates = []
                for image, (segment, gather, inverse) in enumerate(layouts):
                    gate, states[image] = self.gate(
                        hidden[segment][gather], delta[segment][gather], states[image]
                    )
                    native_gates.append(gate[inverse])
                gates = torch.cat(native_gates, dim=0)
                updated = hidden + gates * delta
            if self.spec.diagnostics:
                with torch.no_grad():
                    self.last_diagnostics.append(
                        {
                            "iteration": iteration,
                            "hidden_norm": hidden.float().norm().item(),
                            "candidate_update_norm": delta.float().norm().item(),
                            "actual_update_norm": (updated - hidden).float().norm().item(),
                            "cosine": nn.functional.cosine_similarity(hidden.float(), updated.float(), dim=-1)
                            .mean()
                            .item(),
                            "gate_mean": gates.float().mean().item() if gates is not None else 1.0,
                            "gate_min": gates.float().min().item() if gates is not None else 1.0,
                            "gate_max": gates.float().max().item() if gates is not None else 1.0,
                        }
                    )
            hidden = updated
        for index in range(self.spec.stop, len(original.blocks)):
            hidden = self._block(index, hidden, block_kwargs)
        output = BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=original.merger(hidden))
        return output if return_dict else output.to_tuple()


@contextmanager
def installed_loop(model, spec):
    """Temporarily replace only the vision module; restore it even after failure."""
    original = model.model.visual
    if isinstance(original, LoopedQwen35Vision):
        raise TypeError("A loop adapter is already installed")
    model.requires_grad_(False)
    wrapper = LoopedQwen35Vision(original, spec)
    model.model.visual = wrapper
    try:
        yield wrapper
    finally:
        model.model.visual = original


def save_gate(wrapper, path, metadata):
    if wrapper.gate is None:
        raise ValueError("This baseline has no gate to save")
    torch.save({"spec": asdict(wrapper.spec), "gate": wrapper.gate.state_dict(), "metadata": metadata}, path)
