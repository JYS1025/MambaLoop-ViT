import pytest
import torch
from torch import nn

from looped_vision.frozen_nf4_cache import frozen_nf4_backward_cache


def setup(monkeypatch):
    bnb = pytest.importorskip("bitsandbytes")
    module = bnb.nn.Linear4bit(4, 3, bias=False)
    module.weight.requires_grad_(False)
    module.weight.quant_state = object()
    calls = []

    def dequantize(tensor, state, **kwargs):
        calls.append(state)
        result = tensor.detach().to(torch.float32).clone()
        if kwargs.get("out") is not None:
            kwargs["out"].copy_(result)
            return kwargs["out"]
        return result

    monkeypatch.setattr(bnb.functional, "dequantize_4bit", dequantize)
    return bnb, module, calls, dequantize


def test_frozen_cache_reuses_identical_values_and_invalidates_weight_changes(monkeypatch):
    bnb, module, calls, original = setup(monkeypatch)
    with frozen_nf4_backward_cache(nn.Sequential(module), enabled=True) as stats:
        first = bnb.functional.dequantize_4bit(module.weight, module.weight.quant_state)
        second = bnb.functional.dequantize_4bit(module.weight, module.weight.quant_state)
        assert first is second and len(calls) == 1
        with torch.no_grad():
            module.weight.add_(1)
        changed = bnb.functional.dequantize_4bit(module.weight, module.weight.quant_state)
        torch.testing.assert_close(changed, first + 1)
        assert stats["hits"] == 1 and stats["entries"] == 2
    assert bnb.functional.dequantize_4bit is original


def test_cache_limit_and_explicit_output_preserve_original_calls(monkeypatch):
    bnb, module, calls, _original = setup(monkeypatch)
    with frozen_nf4_backward_cache(module, enabled=True, max_bytes=0) as stats:
        for _ in range(2):
            bnb.functional.dequantize_4bit(module.weight, module.weight.quant_state)
        assert len(calls) == 2 and stats["entries"] == 0
    with frozen_nf4_backward_cache(module, enabled=True):
        output = torch.empty_like(module.weight)
        result = bnb.functional.dequantize_4bit(module.weight, module.weight.quant_state, out=output)
        assert result is output


def test_cache_rejects_trainable_quantized_weights(monkeypatch):
    _bnb, module, _calls, _original = setup(monkeypatch)
    module.weight.requires_grad_(True)
    with pytest.raises(ValueError, match="fully frozen"), frozen_nf4_backward_cache(module, enabled=True):
        pass
