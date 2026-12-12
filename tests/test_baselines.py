from dataclasses import replace

import pytest
import torch
from torch import nn
from transformers import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

from looped_vision.gates import TokenLSTMGate
from looped_vision.layout import native_to_raster_indices
from looped_vision.qwen35 import LoopedQwen35Vision, LoopSpec


@pytest.fixture
def vision():
    torch.manual_seed(42)
    config = Qwen3_5VisionConfig(
        depth=4,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        patch_size=2,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=24,
        num_position_embeddings=64,
    )
    config._attn_implementation = "sdpa"
    return Qwen3_5VisionModel(config).eval()


def inputs():
    torch.manual_seed(4)
    return torch.randn(24, 24), torch.tensor([[1, 4, 6]])


@pytest.mark.parametrize("method", ["original", "naive", "lstm"])
def test_k1_is_exact_upstream_and_no_gate_call(vision, method):
    pixels, grid = inputs()
    expected = vision(pixels, grid)
    wrapper = LoopedQwen35Vision(vision, LoopSpec(method, 1, 1, 3, gate_width=8))
    if wrapper.gate is not None:
        wrapper.gate.register_forward_hook(lambda *_: pytest.fail("Gate called at K=1"))
    actual = wrapper(pixels, grid)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, rtol=0, atol=0)
    torch.testing.assert_close(actual.pooler_output, expected.pooler_output, rtol=0, atol=0)


def test_naive_matches_independently_inserted_block_replays(vision):
    pixels, grid = inputs()
    # Execute the upstream forward, inserting block 1..2 replays after block 2.
    # This tests the adapter's metadata path against a separate reference route.
    captured = {}
    pre = vision.blocks[2].register_forward_pre_hook(
        lambda module, args, kwargs: captured.update(kwargs), with_kwargs=True
    )
    busy = False

    def replay(module, args, output):
        nonlocal busy
        if busy:
            return output
        busy = True
        try:
            for _ in range(2):
                output = vision.blocks[1](output, **captured)
                output = vision.blocks[2](output, **captured)
            return output
        finally:
            busy = False

    post = vision.blocks[2].register_forward_hook(replay)
    reference = vision(pixels, grid)
    pre.remove()
    post.remove()
    wrapper = LoopedQwen35Vision(vision, LoopSpec("naive", 3, 1, 3))
    torch.testing.assert_close(wrapper(pixels, grid).pooler_output, reference.pooler_output)


def test_weight_identity_and_execution_counts(vision):
    wrapper = LoopedQwen35Vision(vision, LoopSpec("naive", 3, 1, 3))
    counts = [0] * 4
    hooks = []
    for index, block in enumerate(vision.blocks):

        def count(module, args, output, index=index):
            counts[index] += 1

        hooks.append(block.register_forward_hook(count))
        assert wrapper.blocks[index] is block
    wrapper(*inputs())
    for hook in hooks:
        hook.remove()
    assert counts == [1, 3, 3, 1]
    assert len({id(p) for p in wrapper.parameters()}) == len(list(wrapper.parameters()))


class ConstantGate(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, current, delta, state=None):
        return current.new_full((len(current), 1), self.value), None


def test_zero_and_one_gate_limits(vision):
    pixels, grid = inputs()
    original = vision(pixels, grid).pooler_output
    naive = LoopedQwen35Vision(vision, LoopSpec("naive", 3, 1, 3))(pixels, grid).pooler_output
    wrapper = LoopedQwen35Vision(vision, LoopSpec("lstm", 3, 1, 3, gate_width=8))
    wrapper.gate = ConstantGate(0)
    torch.testing.assert_close(wrapper(pixels, grid).pooler_output, original)
    wrapper.gate = ConstantGate(1)
    torch.testing.assert_close(wrapper(pixels, grid).pooler_output, naive, atol=1e-6, rtol=1e-5)


def test_raster_coordinates_on_rectangular_grid():
    h, w, m = 4, 6, 2
    native = [
        (gy * m + dy, gx * m + dx)
        for gy in range(h // m)
        for gx in range(w // m)
        for dy in range(m)
        for dx in range(m)
    ]
    gather = native_to_raster_indices(h, w, m)
    assert [native[i] for i in gather.tolist()] == [(y, x) for y in range(h) for x in range(w)]
    torch.testing.assert_close(gather[torch.argsort(gather)], torch.arange(h * w))


def test_gate_gradient_through_frozen_tail_and_step(vision):
    wrapper = LoopedQwen35Vision(vision, LoopSpec("lstm", 3, 1, 3, gate_width=8, diagnostics=True))
    head = nn.Linear(24, 3).requires_grad_(False)
    optimizer = torch.optim.AdamW(wrapper.gate.parameters(), lr=1e-3)
    before = wrapper.gate.input.weight.detach().clone()
    result = wrapper(*inputs()).pooler_output
    nn.functional.cross_entropy(head(result), torch.zeros(len(result), dtype=torch.long)).backward()
    assert wrapper.gate.input.weight.grad.abs().sum() > 0
    assert wrapper.gate.cell.weight_hh.grad.abs().sum() > 0
    assert all(p.grad is None for p in vision.parameters())
    assert all(p.grad is None for p in head.parameters())
    optimizer.step()
    assert not torch.equal(wrapper.gate.input.weight, before)
    for item in wrapper.last_diagnostics:
        assert 0 <= item["gate_min"] <= item["gate_max"] <= 1
        assert item["actual_update_norm"] <= item["candidate_update_norm"] + 1e-5


def test_state_reset_and_image_isolation(vision):
    wrapper = LoopedQwen35Vision(vision, LoopSpec("lstm", 3, 1, 3, gate_width=8))
    a, grid = inputs()
    packed_grid = torch.cat([grid, grid])
    b = a * 2 + 1
    both = wrapper(torch.cat([a, b]), packed_grid).pooler_output
    changed = wrapper(torch.cat([a, b + 7]), packed_grid).pooler_output
    torch.testing.assert_close(both[:6], changed[:6])
    torch.testing.assert_close(both[:6], wrapper(a, grid).pooler_output)
    torch.testing.assert_close(wrapper(a, grid).pooler_output, wrapper(a, grid).pooler_output)


def test_checkpointing_preserves_gate_gradients(vision):
    wrapper = LoopedQwen35Vision(vision, LoopSpec("lstm", 3, 1, 3, gate_width=8))
    wrapper(*inputs()).pooler_output.square().sum().backward()
    expected = {n: p.grad.clone() for n, p in wrapper.gate.named_parameters()}
    wrapper.zero_grad(set_to_none=True)
    wrapper.spec = replace(wrapper.spec, checkpoint_vision=True)
    wrapper(*inputs()).pooler_output.square().sum().backward()
    for name, param in wrapper.gate.named_parameters():
        torch.testing.assert_close(param.grad, expected[name], atol=1e-6, rtol=1e-4)


def test_lstm_k2_does_not_exercise_depth_memory():
    gate = TokenLSTMGate(16, width=8)
    current = torch.randn(12, 16)
    output, _ = gate(current, torch.randn_like(current))
    output.sum().backward()
    assert gate.cell.weight_hh.grad.count_nonzero() == 0
    assert gate.cell.weight_ih.grad.abs().sum() > 0


def test_unsupported_video_is_explicit(vision):
    wrapper = LoopedQwen35Vision(vision, LoopSpec("naive", 2, 1, 3))
    with pytest.raises(NotImplementedError, match="still images"):
        wrapper(torch.randn(24, 24), torch.tensor([[2, 2, 6]]))
