import copy

import pytest
import torch
from torch import nn
from transformers import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

from looped_vision.hybrid_precision import (
    VisionPrecisionBoundary,
    inject_shared_vision_lora,
    select_vision_trainables,
)
from looped_vision.qwen35 import LoopedQwen35Vision, LoopSpec


class SmallVision(nn.Linear):
    @property
    def dtype(self):
        return self.weight.dtype


def test_fp32_vision_survives_outer_autocast_and_returns_input_gradients():
    boundary = VisionPrecisionBoundary(SmallVision(8, 4))
    x = torch.randn(3, 8, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = boundary(x)
        assert y.dtype == torch.float32
        # Emulate the differentiable FP32->BF16 multimodal interface.
        y.to(torch.bfloat16).float().square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.norm() > 0


def adapted_vision(dtype=torch.float32):
    pytest.importorskip("peft")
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
    vision = Qwen3_5VisionModel(config).to(dtype=dtype).eval()
    targets = inject_shared_vision_lora(vision, start=1, stop=3, rank=2, alpha=4)
    return vision, targets


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_lora_targets_and_trainability_survive_loop_installation(dtype):
    vision, targets = adapted_vision(dtype)
    block_ids = [id(b) for b in vision.blocks]
    wrapper = LoopedQwen35Vision(vision, LoopSpec("lstm", 3, 1, 3, gate_width=8))
    # Installation freezes even preinstalled adapters; the final whitelist must
    # restore them while keeping the language model and original weights frozen.
    assert all(not p.requires_grad for p in vision.parameters())
    model = nn.Module()
    model.model = nn.Module()
    model.model.visual = wrapper
    model.model.language_model = nn.Linear(24, 24)
    trainables = select_vision_trainables(model, wrapper)
    assert all(p.dtype == torch.float32 for p in trainables.values())
    assert [id(b) for b in wrapper.blocks] == block_ids
    assert targets == [f"blocks.{i}.attn.{n}" for i in [1, 2] for n in ["qkv", "proj"]]
    assert sum(p.numel() for n, p in trainables.items() if ".lora_" in n) == 768
    assert len([n for n in trainables if ".lora_" in n]) == 8
    assert all(not p.requires_grad for p in model.model.language_model.parameters())
    assert all(not p.requires_grad for n, p in vision.named_parameters() if ".lora_" not in n)
    with pytest.raises(ValueError, match="already installed"):
        inject_shared_vision_lora(vision, start=1, stop=3, rank=2)


def test_checkpoint_first_lora_block_without_input_grad_and_match_reference():
    vision, _ = adapted_vision()
    reference = copy.deepcopy(vision)
    actual = LoopedQwen35Vision(vision, LoopSpec("naive", 3, 1, 3, checkpoint_vision=True))
    expected = LoopedQwen35Vision(reference, LoopSpec("naive", 3, 1, 3, checkpoint_vision=False))
    for module in [vision, reference]:
        for name, p in module.named_parameters():
            if ".lora_" in name:
                p.requires_grad_(True)
    calls = []
    hook = vision.blocks[1].register_forward_pre_hook(lambda _m, args: calls.append(args[0].requires_grad))
    torch.manual_seed(4)
    pixels, grid = torch.randn(24, 24), torch.tensor([[1, 4, 6]])
    actual(pixels, grid).pooler_output.square().mean().backward()
    expected(pixels, grid).pooler_output.square().mean().backward()
    hook.remove()
    assert calls[0] is False
    # Three forward calls and three backward recomputations. The old condition
    # skipped checkpointing the first execution because its input was frozen.
    assert len(calls) == 6
    for (name, p), (other, q) in zip(vision.named_parameters(), reference.named_parameters()):
        assert name == other
        if ".lora_" in name:
            torch.testing.assert_close(p.grad, q.grad)
        else:
            assert p.grad is q.grad is None
    assert vision.blocks[1].attn.qkv.lora_B["default"].weight.grad.norm() > 0


def test_k1_lora_manual_checkpoint_matches_native_output_and_gradients():
    vision, _ = adapted_vision()
    reference = copy.deepcopy(vision)
    wrapper = LoopedQwen35Vision(vision, LoopSpec("original", 1, 1, 3, checkpoint_vision=True))
    for module in [vision, reference]:
        for name, parameter in module.named_parameters():
            parameter.requires_grad_(".lora_" in name)
    pixels, grid = torch.randn(24, 24), torch.tensor([[1, 4, 6]])
    expected = reference(pixels, grid).pooler_output
    actual = wrapper(pixels, grid).pooler_output
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.square().mean().backward()
    expected.square().mean().backward()
    for (name, p), (_, q) in zip(vision.named_parameters(), reference.named_parameters()):
        if ".lora_" in name:
            torch.testing.assert_close(p.grad, q.grad)
