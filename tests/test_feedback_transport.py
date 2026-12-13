"""The diagnostic must keep the first-pass residual when a branch is held."""

import pytest
import torch
from torch import nn

from experiments.feedback.encoder import Window, run_blocks
from experiments.feedback.transport import spill, support, window_pass
from experiments.feedback.transport_stats import PATHS, SEEDS, STAGES, WINDOW, name, transport_summary


class MeanAttention(nn.Module):
    def forward(self, h, gain):
        return gain * h.mean(0, keepdim=True).expand_as(h)


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = MeanAttention()
        self.norm1 = self.norm2 = nn.Identity()
        self.mlp = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.mlp.weight.copy_(0.5 * torch.eye(2))

    def forward(self, x, **meta):
        middle = x + self.attn(self.norm1(x), **meta)
        return middle + self.mlp(self.norm2(middle))


def test_holding_attention_prevents_cross_patch_response_and_preserves_residual():
    blocks = nn.ModuleList([TinyBlock() for _ in range(3)])
    window = Window(1, 3)
    metadata = {"gain": 0.5}
    x = torch.arange(16, dtype=torch.float32).reshape(8, 2)
    original, anchor = window_pass(blocks, window, metadata, x)
    assert torch.equal(original[-1], run_blocks(blocks, x, metadata, 1, 3))
    for path in PATHS:
        frozen, _ = window_pass(blocks, window, metadata, x, path, anchor)
        assert all(torch.equal(a, b) for a, b in zip(frozen, original, strict=True))
    corrected = x.clone()
    corrected[0] += 4
    native, _ = window_pass(blocks, window, metadata, corrected)
    assert torch.equal(native[-1], run_blocks(blocks, corrected, metadata, 1, 3))
    assert not torch.equal(native[-1][1:], original[-1][1:])
    for mode, multiplier in (("hold_attn", 2.25), ("hold_both", 1.0)):
        locked, _ = window_pass(blocks, window, metadata, corrected, mode, anchor)
        torch.testing.assert_close(locked[-1] - original[-1], (corrected - x) * multiplier)
    locked, _ = window_pass(blocks, window, metadata, corrected, "hold_mlp", anchor)
    assert not torch.equal(locked[-1][1:], original[-1][1:])
    gate = torch.ones(8, 1)
    assert support(gate).flatten().tolist() == [True, True] + [False] * 6
    ratios = spill(blocks, window, metadata, original, anchor, corrected, gate)
    assert ratios[0] == 0 and 0 < ratios[1] < ratios[-1] < 1
    with pytest.raises(ValueError):
        window_pass(blocks, window, metadata, x, "hold_both")
    with pytest.raises(ValueError):
        support(torch.ones(9, 1))


def test_transport_statistics_require_matching_input():
    answer = {"question_id": "1", "image_id": "i"}
    spatial = dict(answer)
    for seed in SEEDS:
        for step in WINDOW:
            answer[f"s{seed}_spill_{step}"] = 0 if step == "input" else 0.3
        for path in PATHS:
            k = name(seed, path)
            answer[k + "_correct"] = int(path == "normal")
            answer[k + "_nll"] = 0.1
            for point in STAGES:
                spatial[k + "_" + point + "_auc"] = 0.6
                spatial[k + "_" + point + "_mean"] = 0.1
                spatial[k + "_" + point + "_gap"] = 0.02 if point != "input" and path == "hold_attn" else 0
    s = transport_summary([answer], [spatial])["by_seed"]["42"]
    diffs = s["change_from_normal"]["hold_attn"]
    assert diffs["accuracy_pp"]["estimate"] == -100
    assert diffs["merger_gap"]["estimate"] == pytest.approx(0.02)
    spatial[name(42, "hold_mlp") + "_input_auc"] = 0.3
    with pytest.raises(ValueError):
        transport_summary([answer], [spatial])
