"""Per-token GRU memory over loop depth, used only to generate update gates."""

import math

import torch
from torch import nn


class TokenGRUGate(nn.Module):
    """Return (scalar visual-update gate, next per-token GRU state).

    Inputs are raster-ordered [tokens, hidden_size] tensors for ONE image.
    GRUCell treats tokens as independent batch rows; recurrence is over loop
    depth, never across spatial tokens. State is explicit and never detached.
    The GRU's internal update gate retains memory; the output sigmoid instead
    controls how much of the candidate VISUAL update to accept.
    """

    def __init__(self, hidden_size, width=128, gate_bias=-2.0, update_bias=1.0):
        super().__init__()
        if any(type(value) is not int or value < 1 for value in (hidden_size, width)):
            raise ValueError("hidden_size and width must be positive integers")
        if any(
            type(value) not in (int, float) or not math.isfinite(value) for value in (gate_bias, update_bias)
        ):
            raise ValueError("Gate and GRU update biases must be finite numbers")
        self.hidden_size = hidden_size
        self.width = width
        self.input = nn.Linear(2 * hidden_size, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.cell = nn.GRUCell(width, width)
        self.output = nn.Linear(width, 1)
        nn.init.xavier_uniform_(self.input.weight)
        nn.init.normal_(self.output.weight, std=1e-3)
        nn.init.constant_(self.output.bias, gate_bias)
        # PyTorch packs (reset, update, new). Positive update bias favors
        # retaining the depth-memory state; it is NOT the visual gate bias.
        nn.init.zeros_(self.cell.bias_ih)
        nn.init.zeros_(self.cell.bias_hh)
        with torch.no_grad():
            self.cell.bias_ih[width : 2 * width].fill_(update_bias)

    def forward(self, current, delta, state=None):
        if current.ndim != 2 or current.shape != delta.shape or current.shape[-1] != self.hidden_size:
            raise ValueError("Expected matching [tokens, hidden_size] current and delta")
        if not current.is_floating_point() or current.dtype != delta.dtype:
            raise ValueError("Current and delta must have the same floating dtype")
        if current.device != delta.device or current.device != self.input.weight.device:
            raise ValueError("Inputs and gate parameters must be on the same device")
        if state is not None and (
            not isinstance(state, torch.Tensor)
            or state.shape != (len(current), self.width)
            or state.device != current.device
            or state.dtype != self.input.weight.dtype
        ):
            raise ValueError("State must be [tokens, width] in the gate parameter dtype/device")
        # The enclosing VLM may use BF16 autocast, but gate/vision math stays
        # FP32 in the production runtime. No frozen downstream graph is detached.
        with torch.autocast(device_type=current.device.type, enabled=False):
            features = torch.cat((current, delta), dim=-1).to(self.input.weight.dtype)
            features = self.norm(self.input(features))
            next_state = self.cell(features, state)
            gates = self.output(next_state).sigmoid()
        return gates.to(current.dtype), next_state
