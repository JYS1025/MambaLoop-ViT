"""Compare the refactored recurrence against the pinned upstream computation."""

import inspect

import pytest
import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from looped_vision.delta_execution import delta_execution, stacked_delta_rule


@pytest.mark.parametrize("length", [5, 64, 65, 129])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_stacked_reference_preserves_forward_and_all_input_gradients(length, dtype):
    generator = torch.Generator().manual_seed(73)
    q, k, v = [torch.randn(2, length, 2, 4, generator=generator).to(dtype).requires_grad_() for _ in range(3)]
    g = (-torch.rand(2, length, 2, generator=generator)).requires_grad_()
    beta = torch.rand(2, length, 2, generator=generator).to(dtype).requires_grad_()
    inputs = (q, k, v, g, beta)
    reference = inspect.unwrap(qwen.torch_chunk_gated_delta_rule)
    expected = reference(*inputs, use_qk_l2norm_in_kernel=True)[0]
    weights = torch.randn(expected.shape, generator=generator)
    gradients = torch.autograd.grad((expected.float() * weights).sum(), inputs)
    actual = stacked_delta_rule(*inputs, use_qk_l2norm_in_kernel=True)
    actual_gradients = torch.autograd.grad((actual.float() * weights).sum(), inputs)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for a, b in zip(actual_gradients, gradients, strict=True):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-4)


def test_backend_restores_original_on_failure_and_keeps_evaluation_path(monkeypatch):
    original = qwen.torch_chunk_gated_delta_rule
    marker = object()
    calls = []

    def reference(*args, **kwargs):
        calls.append(kwargs)
        return marker

    monkeypatch.setattr(qwen, "torch_chunk_gated_delta_rule", reference)
    with pytest.raises(RuntimeError, match="intentional"), delta_execution("stack"):
        with torch.no_grad():
            assert qwen.torch_chunk_gated_delta_rule(None, None, None, None, None) is marker
        assert (
            qwen.torch_chunk_gated_delta_rule(None, None, None, None, None, output_final_state=True) is marker
        )
        raise RuntimeError("intentional")
    assert qwen.torch_chunk_gated_delta_rule is reference
    assert len(calls) == 2
    monkeypatch.setattr(qwen, "torch_chunk_gated_delta_rule", original)
