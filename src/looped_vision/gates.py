"""Token-independent LSTM gate generator; recurrence is along depth, not space."""

import torch
from torch import nn


class ScalarGate(nn.Module):
    """One fixed or learned sigmoid logit shared across tokens and loop steps."""

    def __init__(self, bias=-2.0, *, learnable=False):
        super().__init__()
        value = torch.tensor(float(bias), dtype=torch.float32)
        if learnable:
            self.logit = nn.Parameter(value)
        else:
            self.register_buffer("logit", value)

    def forward(self, current, delta, state=None):
        if current.ndim != 2 or current.shape != delta.shape:
            raise ValueError("Scalar gate requires matching [tokens, hidden] inputs")
        return self.logit.sigmoid().to(current.dtype).expand(len(current), 1), None


class TokenLSTMGate(nn.Module):
    """Project [H, delta] into an LSTMCell and emit one bounded gate per token.

    State is passed explicitly by the caller, has shape [tokens, width], and must
    be initialized separately for each image/vision forward. At K=2 there is only
    one cell call: recurrent weights and forget gates need not receive gradients.
    """

    def __init__(self, hidden_size: int, width: int = 128, gate_bias: float = -2.0):
        super().__init__()
        if hidden_size < 1 or width < 1:
            raise ValueError("hidden_size and width must be positive")
        self.width = width
        self.input = nn.Linear(2 * hidden_size, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.cell = nn.LSTMCell(width, width)
        self.output = nn.Linear(width, 1)
        nn.init.xavier_uniform_(self.input.weight)
        nn.init.normal_(self.output.weight, std=1e-3)
        nn.init.constant_(self.output.bias, gate_bias)
        with torch.no_grad():
            # PyTorch gate order: input, forget, candidate, output.
            self.cell.bias_ih[width : 2 * width].fill_(1.0)
            self.cell.bias_hh[width : 2 * width].zero_()

    def forward(self, current, delta, state=None):
        if current.ndim != 2 or current.shape != delta.shape:
            raise ValueError("Gate inputs must have identical [tokens, hidden] shapes")
        # Keep the small gate in its own parameter dtype (FP32 in experiments).
        with torch.autocast(device_type=current.device.type, enabled=False):
            x = torch.cat([current, delta], dim=-1).to(self.input.weight.dtype)
            z = self.norm(self.input(x))
            hidden, cell = self.cell(z, state)
            gate = self.output(hidden).sigmoid()
        return gate.to(current.dtype), (hidden, cell)
