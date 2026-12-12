"""Initialization must preserve the function and survive adapter-only checkpoints."""

import copy
import json
from pathlib import Path

import pytest
import torch
from transformers import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

from experiments.window_spectral.adapters import inject_adapters, target_names
from experiments.window_spectral.config import load_config
from looped_vision.hybrid_precision import select_vision_trainables
from looped_vision.model_runtime import parameter_hash
from looped_vision.qwen35 import LoopedQwen35Vision, LoopSpec
from looped_vision.trainer import restore_parameters


def tiny_vision():
    torch.manual_seed(71)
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
    return Qwen3_5VisionModel(config).float().eval()


def install(vision, cache, initialization="pissa", **settings):
    return inject_adapters(
        vision,
        scope="all_attention_mlp",
        start=1,
        stop=3,
        rank=2,
        alpha=4,
        initialization=initialization,
        cache_path=cache if initialization == "pissa" else None,
        **settings,
    )


def trainables(vision, loops):
    wrapper = LoopedQwen35Vision(vision, LoopSpec("naive", loops, 1, 3))
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.visual = wrapper
    model.model.language_model = torch.nn.Linear(24, 24)
    return wrapper, select_vision_trainables(model, wrapper)


@pytest.mark.parametrize("loops", [1, 2, 3])
@pytest.mark.parametrize("initialization", ["zero", "pissa"])
def test_initial_function_and_block_identity(tmp_path, loops, initialization):
    vision = tiny_vision()
    reference = copy.deepcopy(vision)
    blocks = [id(block) for block in vision.blocks]
    pixels, grid = torch.randn(24, 24), torch.tensor([[1, 4, 6]])
    expected = LoopedQwen35Vision(reference, LoopSpec("naive", loops, 1, 3))(pixels, grid).pooler_output
    metadata = install(vision, tmp_path / "initial.pt", initialization)
    assert blocks == [id(block) for block in vision.blocks]
    assert len(metadata["targets"]) == 16
    assert max(c["max_weight_abs_error"] for c in metadata["function_preservation"]) < 2e-7
    wrapper, parameters = trainables(vision, loops)
    actual = wrapper(pixels, grid).pooler_output
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    if initialization == "pissa":
        actual.square().mean().backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
            for p in parameters.values()
        )
        assert all(p.grad is None for p in vision.parameters() if not p.requires_grad)


def test_saved_pissa_factors_reconstruct_residual_and_trained_output(tmp_path, monkeypatch):
    vision = tiny_vision()
    fresh = copy.deepcopy(vision)
    cache = tmp_path / "initial.pt"
    original_hash = parameter_hash(dict(vision.named_parameters()))
    first_metadata = install(vision, cache)
    wrapper, parameters = trainables(vision, 2)
    pixels, grid = torch.randn(24, 24), torch.tensor([[1, 4, 6]])
    optimizer = torch.optim.AdamW(parameters.values(), lr=1e-3)
    wrapper(pixels, grid).pooler_output.square().mean().backward()
    optimizer.step()
    saved = {n: p.detach().clone() for n, p in parameters.items()}
    expected = wrapper(pixels, grid).pooler_output.detach()
    # Resume must not redo an SVD or choose another set of singular vectors.
    monkeypatch.setattr(torch.linalg, "svd", lambda *a, **k: pytest.fail("Unexpected SVD on reload"))
    torch.manual_seed(999)
    second_metadata = install(fresh, cache)
    assert first_metadata == second_metadata
    restored, restored_parameters = trainables(fresh, 2)
    restore_parameters(restored_parameters, saved)
    torch.testing.assert_close(restored(pixels, grid).pooler_output, expected, atol=0, rtol=0)
    assert original_hash == parameter_hash(dict(tiny_vision().named_parameters()))


def test_artifact_rejects_different_base_and_modified_factors(tmp_path):
    cache = tmp_path / "initial.pt"
    install(tiny_vision(), cache)
    different = tiny_vision()
    with torch.no_grad():
        different.blocks[0].attn.qkv.weight.add_(0.01)
    with pytest.raises(ValueError, match="incompatible"):
        install(different, cache)
    payload = torch.load(cache, weights_only=True)
    next(iter(payload["adapters"].values())).add_(0.1)
    torch.save(payload, cache)
    with pytest.raises(ValueError, match="checksum"):
        install(tiny_vision(), cache)


def test_full_tower_targets_do_not_depend_on_loop_location():
    vision = tiny_vision()
    assert target_names(vision, "all_attention_mlp", 0, 2) == target_names(vision, "all_attention_mlp", 2, 4)
    assert target_names(vision, "shared_attention", 0, 2) != target_names(vision, "shared_attention", 2, 4)


def test_experiment_configs_and_matched_controls():
    configs = [load_config(p) for p in sorted(Path("experiments/window_spectral/configs").glob("*.json"))]
    assert len(configs) >= 6
    assert len({c["training"]["train_manifest"] for c in configs}) == 1
    assert len({c["train_limit"] for c in configs}) == 1
    assert all(c["adapter"]["scope"] == "all_attention_mlp" for c in configs)
    assert (
        len({c["adapter"]["init_cache"] for c in configs if c["adapter"]["initialization"] == "pissa"}) == 1
    )
    assert {c["loop"]["loops"] for c in configs} >= {1, 2, 3}


def test_unknown_config_override_is_rejected(tmp_path):
    path = Path("experiments/window_spectral/configs/primary_12_19_k2_pissa.json")
    config = json.loads(path.read_text())
    config["overrides"]["unexpected"] = 1
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Unknown"):
        load_config(bad)
