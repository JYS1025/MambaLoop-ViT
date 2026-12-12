import importlib.util
from pathlib import Path

import pytest
import torch
from transformers import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

from experiments.gru_gating.encoder import GRULoopedQwen35Vision, GRULoopSpec
from looped_vision.model_runtime import parameter_hash
from looped_vision.qwen35 import LoopedQwen35Vision, LoopSpec

spec = importlib.util.spec_from_file_location(
    "gate_diagnostic", Path(__file__).resolve().parents[1] / "scripts/diagnose_gru_gate.py"
)
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)


def test_gate_interventions_preserve_weights_and_restore_original_even_on_error():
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
    vision = Qwen3_5VisionModel(config).float().eval()
    wrapper = GRULoopedQwen35Vision(vision, GRULoopSpec(loops=2, start=1, stop=3, gate_width=8))
    pixels, grid = torch.randn(24, 24), torch.tensor([[1, 4, 6]])
    original_spec, original_gate = wrapper.spec, wrapper.gate
    before = parameter_hash(dict(wrapper.named_parameters()))
    with torch.inference_mode():
        expected = wrapper(pixels, grid).pooler_output
        with diagnostic.intervention(wrapper, loops=1):
            skipped = wrapper(pixels, grid).pooler_output
        with diagnostic.intervention(wrapper, constant=0.0):
            zero = wrapper(pixels, grid).pooler_output
        torch.testing.assert_close(zero, skipped)
        with diagnostic.intervention(wrapper, constant=1.0):
            opened = wrapper(pixels, grid).pooler_output
        naive = LoopedQwen35Vision(vision, LoopSpec("naive", 2, 1, 3))(pixels, grid).pooler_output
        torch.testing.assert_close(opened, naive, atol=1e-6, rtol=1e-5)
        with pytest.raises(RuntimeError), diagnostic.intervention(wrapper, constant=0.0):
            raise RuntimeError("intentional")
        assert wrapper.spec is original_spec and wrapper.gate is original_gate
        torch.testing.assert_close(wrapper(pixels, grid).pooler_output, expected, rtol=0, atol=0)
    assert before == parameter_hash(dict(wrapper.named_parameters()))


def test_fp32_difference_can_disappear_at_bf16_language_boundary():
    result = diagnostic.feature_distance(torch.ones(3, 8) * 1.001, torch.ones(3, 8))
    assert result["relative_l2"] > 0
    assert result["bf16_equal_fraction"] == 1
    assert result["bf16_all_equal"]


def test_gate_distribution_distinguishes_closed_and_open_gates():
    closed, opened = diagnostic.distribution(torch.zeros(10)), diagnostic.distribution(torch.ones(10))
    assert closed["fraction_below"]["0.01"] == 1 and closed["mean"] == 0
    assert opened["fraction_below"]["0.01"] == 0 and opened["mean"] == 1
