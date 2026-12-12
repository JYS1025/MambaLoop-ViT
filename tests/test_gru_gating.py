"""CPU correctness checks with the pinned, real Qwen3.5 vision implementation."""

import json
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

from experiments.gru_gating.config import load_config
from experiments.gru_gating.encoder import GRULoopedQwen35Vision, GRULoopSpec, installed_gru_loop
from experiments.gru_gating.gate import TokenGRUGate
from experiments.window_spectral.adapters import inject_adapters
from experiments.window_spectral.config import load_config as load_reference_config
from looped_vision.hybrid_precision import VisionPrecisionBoundary, select_vision_trainables
from looped_vision.model_runtime import parameter_hash
from looped_vision.qwen35 import LoopedQwen35Vision, LoopSpec
from looped_vision.trainer import make_optimizer, read_checkpoint, train


def tiny_vision():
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
    return Qwen3_5VisionModel(config).float().eval()


@pytest.fixture
def vision():
    return tiny_vision()


def inputs():
    generator = torch.Generator().manual_seed(4)
    return torch.randn(24, 24, generator=generator), torch.tensor([[1, 4, 6]])


def wrap(vision, loops=3, **kwargs):
    return GRULoopedQwen35Vision(vision, GRULoopSpec(loops=loops, start=1, stop=3, gate_width=8, **kwargs))


def vlm(vision):
    model = nn.Module()
    model.model = nn.Module()
    model.model.visual = vision
    model.model.language_model = nn.Linear(24, 24)
    return model


def test_gru_equations_and_outer_gate_match_independent_reference():
    torch.manual_seed(55)
    gate = TokenGRUGate(16, width=8)
    current, delta, state = torch.randn(7, 16), torch.randn(7, 16), torch.randn(7, 8)
    actual_gate, actual_state = gate(current, delta, state)
    z = gate.norm(F.linear(torch.cat((current, delta), -1), gate.input.weight))
    ir, iz, inn = F.linear(z, gate.cell.weight_ih, gate.cell.bias_ih).chunk(3, -1)
    hr, hz, hn = F.linear(state, gate.cell.weight_hh, gate.cell.bias_hh).chunk(3, -1)
    reset, retain = (ir + hr).sigmoid(), (iz + hz).sigmoid()
    candidate = (inn + reset * hn).tanh()
    expected_state = (1 - retain) * candidate + retain * state
    expected_gate = F.linear(expected_state, gate.output.weight, gate.output.bias).sigmoid()
    torch.testing.assert_close(actual_state, expected_state)
    torch.testing.assert_close(actual_gate, expected_gate)


def test_gate_count_initialization_range_and_autocast():
    gate = TokenGRUGate(1024)
    assert sum(p.numel() for p in gate.parameters()) == 361601
    current, delta = torch.randn(8, 1024), torch.randn(8, 1024)
    expected_gate, expected_state = gate(current, delta)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual_gate, actual_state = gate(current, delta)
    assert actual_gate.dtype == actual_state.dtype == torch.float32
    torch.testing.assert_close(actual_gate, expected_gate, atol=0, rtol=0)
    torch.testing.assert_close(actual_state, expected_state, atol=0, rtol=0)
    assert actual_gate.shape == (8, 1)
    assert torch.isfinite(actual_gate).all() and torch.isfinite(actual_state).all()
    assert torch.all((actual_gate >= 0) & (actual_gate <= 1))
    assert abs(actual_gate.mean().item() - torch.sigmoid(torch.tensor(-2.0)).item()) < 0.003


@pytest.mark.parametrize("bad", [0, -1, True, 2.5])
def test_invalid_gate_dimensions(bad):
    with pytest.raises(ValueError, match="positive integers"):
        TokenGRUGate(16, width=bad)


def test_gate_rejects_malformed_inputs_and_state():
    gate, current = TokenGRUGate(16, 8), torch.randn(5, 16)
    for delta in (torch.randn(4, 16), torch.randn(5, 15), current.double()):
        with pytest.raises(ValueError):
            gate(current, delta)
    for state in (torch.randn(4, 8), torch.randn(5, 8).double(), (current, current)):
        with pytest.raises(ValueError, match="State"):
            gate(current, current, state)
    with pytest.raises(ValueError, match="finite"):
        TokenGRUGate(16, gate_bias=float("nan"))


def test_tokens_are_independent_and_depth_state_is_not_detached():
    gate = TokenGRUGate(16, 8)
    current, delta = torch.randn(5, 16), torch.randn(5, 16)
    state = torch.randn(5, 8)
    g, s = gate(current, delta, state)
    order = torch.tensor([4, 0, 3, 1, 2])
    gp, sp = gate(current[order], delta[order], state[order])
    torch.testing.assert_close(gp, g[order])
    torch.testing.assert_close(sp, s[order])
    first = current.detach().clone().requires_grad_(True)
    _, previous_state = gate(first, delta)
    second_gate, _ = gate(current, delta, previous_state)
    second_gate.sum().backward()
    assert first.grad.abs().sum() > 0


@pytest.mark.parametrize("loops", [2, 3])
def test_only_k3_exercises_recurrent_weights(loops):
    gate = TokenGRUGate(16, 8)
    current, state = torch.randn(5, 16), None
    for _ in range(loops - 1):
        output, state = gate(current, torch.randn_like(current), state)
    output.sum().backward()
    recurrent_nonzero = gate.cell.weight_hh.grad.count_nonzero().item()
    reset_nonzero = gate.cell.weight_ih.grad[:8].count_nonzero().item()
    assert (recurrent_nonzero > 0) == (loops == 3)
    assert (reset_nonzero > 0) == (loops == 3)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in gate.parameters())


def test_k1_is_bitwise_native_without_calling_gate(vision):
    pixels, grid = inputs()
    expected = vision(pixels, grid)
    wrapper = wrap(vision, loops=1)
    wrapper.gate.register_forward_hook(lambda *_: pytest.fail("K=1 called the gate"))
    actual = wrapper(pixels, grid)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, rtol=0, atol=0)
    torch.testing.assert_close(actual.pooler_output, expected.pooler_output, rtol=0, atol=0)


def test_shared_blocks_and_shared_gate_execution_count(vision):
    wrapper = wrap(vision)
    counts, gate_ids, hooks = [0] * 4, [], []
    for index, block in enumerate(vision.blocks):
        assert wrapper.blocks[index] is block

        def count(_module, _args, _output, index=index):
            counts[index] += 1

        hooks.append(block.register_forward_hook(count))
    hooks.append(wrapper.gate.register_forward_hook(lambda module, *_: gate_ids.append(id(module))))
    wrapper(*inputs())
    for hook in hooks:
        hook.remove()
    assert counts == [1, 3, 3, 1]
    assert gate_ids == [id(wrapper.gate)] * 2


class ConstantGate(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, current, delta, state=None):
        return current.new_full((len(current), 1), self.value), None


def test_outer_gate_zero_and_one_limits(vision):
    pixels, grid = inputs()
    native = vision(pixels, grid).pooler_output
    naive = LoopedQwen35Vision(vision, LoopSpec("naive", 3, 1, 3))(pixels, grid).pooler_output
    wrapper = wrap(vision)
    wrapper.gate = ConstantGate(0)
    torch.testing.assert_close(wrapper(pixels, grid).pooler_output, native)
    wrapper.gate = ConstantGate(1)
    torch.testing.assert_close(wrapper(pixels, grid).pooler_output, naive, atol=1e-6, rtol=1e-5)


def test_gradient_flows_through_frozen_tail_and_gate_updates(vision):
    wrapper = wrap(vision, diagnostics=True)
    head = nn.Linear(24, 3).requires_grad_(False)
    optimizer = torch.optim.AdamW(wrapper.gate.parameters(), lr=1e-3)
    before = wrapper.gate.input.weight.detach().clone()
    result = wrapper(*inputs()).pooler_output
    F.cross_entropy(head(result), torch.zeros(len(result), dtype=torch.long)).backward()
    assert wrapper.gate.input.weight.grad.abs().sum() > 0
    assert wrapper.gate.cell.weight_hh.grad.abs().sum() > 0
    assert all(p.grad is None for p in vision.parameters())
    assert all(p.grad is None for p in head.parameters())
    optimizer.step()
    assert not torch.equal(wrapper.gate.input.weight, before)
    for item in wrapper.last_diagnostics:
        assert 0 <= item["gate_min"] <= item["gate_max"] <= 1


@pytest.mark.parametrize("independent_images", [False, True])
def test_state_reset_and_variable_image_isolation(vision, independent_images):
    wrapper = wrap(vision, independent_images=independent_images)
    a, grid = inputs()
    b = torch.randn(16, 24)
    grids = torch.cat((grid, torch.tensor([[1, 4, 4]])))
    states = []
    handle = wrapper.gate.register_forward_pre_hook(lambda _m, args: states.append(args[2]))
    both = wrapper(torch.cat((a, b)), grids).pooler_output
    handle.remove()
    assert sum(state is None for state in states) == 2
    assert sum(state is not None for state in states) == 2
    assert all(state.shape[-1] == 8 for state in states if state is not None)
    changed = wrapper(torch.cat((a, b + 7)), grids).pooler_output
    alone = wrapper(a, grid).pooler_output
    torch.testing.assert_close(both[:6], changed[:6])
    torch.testing.assert_close(both[:6], alone)
    torch.testing.assert_close(both[6:], wrapper(b, grids[1:]).pooler_output)
    torch.testing.assert_close(alone, wrapper(a, grid).pooler_output, atol=0, rtol=0)


def test_checkpointing_preserves_gate_output_and_gradients(vision):
    wrapper = wrap(vision)
    expected_output = wrapper(*inputs()).pooler_output
    expected_output.square().sum().backward()
    expected = {name: p.grad.clone() for name, p in wrapper.gate.named_parameters()}
    wrapper.zero_grad(set_to_none=True)
    wrapper.spec = replace(wrapper.spec, checkpoint_vision=True)
    actual = wrapper(*inputs()).pooler_output
    actual.square().sum().backward()
    torch.testing.assert_close(actual, expected_output, atol=0, rtol=0)
    for name, param in wrapper.gate.named_parameters():
        torch.testing.assert_close(param.grad, expected[name], atol=1e-6, rtol=1e-4)


def test_temporary_install_restores_original_on_failure(vision):
    model = vlm(vision)
    with (
        pytest.raises(RuntimeError, match="intentional"),
        installed_gru_loop(model, GRULoopSpec(loops=3, start=1, stop=3, gate_width=8)) as wrapper,
    ):
        assert model.model.visual is wrapper
        with pytest.raises(TypeError, match="already installed"), installed_gru_loop(model, wrapper.spec):
            pass
        raise RuntimeError("intentional")
    assert model.model.visual is vision


def test_configs_match_existing_pissa_protocol_and_naive_k3_control():
    reference = load_reference_config("experiments/window_spectral/configs_100k/primary_100k.json")
    for k in (2, 3):
        config = load_config(f"experiments/gru_gating/configs/gru_k{k}_100k.json")
        assert config["loop"] == {"start": 12, "stop": 20, "loops": k}
        assert config["training"] == reference["training"]
        assert config["adapter"] == reference["adapter"]
        assert config["train_limit"] == 100000
    naive = load_reference_config("experiments/gru_gating/configs/naive_k3_100k.json")
    assert naive["loop"]["loops"] == 3 and naive["adapter"] == reference["adapter"]


@pytest.mark.parametrize("change", ["k1", "parallel", "unknown", "width", "bias"])
def test_invalid_training_configs_are_rejected(tmp_path, change):
    raw = json.loads(Path("experiments/gru_gating/configs/gru_k2_100k.json").read_text())
    if change == "k1":
        raw["loop"]["loops"] = 1
    elif change == "parallel":
        raw["overrides"]["parallel_examples"] = 2
    elif change == "unknown":
        raw["gate"]["unknown"] = 1
    elif change == "width":
        raw["gate"]["width"] = True
    else:
        raw["gate"]["bias"] = float("nan")
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        load_config(path)


def test_runtime_composition_preserves_pissa_weights_rng_and_cleanup(tmp_path, monkeypatch):
    import experiments.gru_gating.runtime as module

    original = tiny_vision()
    inject_adapters(
        original,
        scope="all_attention_mlp",
        start=1,
        stop=3,
        rank=2,
        alpha=4,
        initialization="pissa",
        cache_path=tmp_path / "pissa.pt",
    )
    model = vlm(original)
    reference_wrapper = LoopedQwen35Vision(original, LoopSpec("naive", 3, 1, 3))
    boundary = VisionPrecisionBoundary(reference_wrapper)
    model.model.visual = boundary
    lora_params = select_vision_trainables(model, reference_wrapper)
    initial_lora = parameter_hash(lora_params)

    @contextmanager
    def reference(_config, *, before_adapter=None):
        assert "gate" not in _config
        yield model, reference_wrapper, lora_params, {"initial_trainable_sha256": initial_lora}

    monkeypatch.setattr(module, "reference_runtime", reference)
    config = {
        "training": {"seed": 42, "checkpoint_vision": True, "independent_images": False},
        "loop": {"start": 1, "stop": 3, "loops": 3},
        "gate": {"kind": "gru", "width": 8, "bias": -2.0, "update_bias": 1.0},
    }
    rng = torch.get_rng_state().clone()
    with module.runtime(config) as (actual_model, wrapper, parameters, metadata):
        assert actual_model is model and wrapper.original is original
        assert (
            parameter_hash({n: p for n, p in parameters.items() if n.startswith("vision.")}) == initial_lora
        )
        torch.testing.assert_close(torch.get_rng_state(), rng, atol=0, rtol=0)
        assert metadata["initial_lora_sha256"] == initial_lora
        assert metadata["gate_parameters"] == sum(p.numel() for p in wrapper.gate.parameters())
        assert metadata["initial_trainable_sha256"] == parameter_hash(parameters)
        assert all(p.dtype == torch.float32 for p in parameters.values())
        assert all(not p.requires_grad for p in model.model.language_model.parameters())
        wrapper(*inputs()).pooler_output.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters.values())
        optimizer = make_optimizer(
            parameters,
            {"gate_lr": 1e-4, "lora_lr": 3e-5, "scalar_lr": 1e-3, "weight_decay": 0.0, "betas": [0.9, 0.999]},
        )
        assert {g["name"]: g["lr"] for g in optimizer.param_groups} == {"gate": 1e-4, "lora": 3e-5}
    assert model.model.visual is boundary
    with pytest.raises(RuntimeError, match="intentional"), module.runtime(config):
        raise RuntimeError("intentional")
    assert model.model.visual is boundary


class TinyDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, index):
        pixels, grid = inputs()
        return {"id": str(index), "pixels": pixels + index / 10, "grid": grid}


def test_gate_training_checkpoint_resume_matches_uninterrupted(tmp_path):
    from looped_vision.model_runtime import DEFAULTS

    config = {
        **DEFAULTS,
        "epochs": 2,
        "gradient_accumulation": 2,
        "num_workers": 0,
        "pin_memory": False,
        "save_interval": 1,
        "eval_interval": 100,
        "gate_lr": 1e-3,
        "dev_accuracy_samples_seen": [],
    }
    identity = {"family": "gru_gated_vision_v1", "config": config}

    def run(output, *, resume=None, stop=None):
        wrapper = wrap(tiny_vision())
        head = nn.Linear(24, 3).requires_grad_(False)
        params = {"gate." + name: p for name, p in wrapper.gate.named_parameters()}

        def loss(item):
            result = head(wrapper(item["pixels"], item["grid"]).pooler_output)
            return F.cross_entropy(result, torch.zeros(len(result), dtype=torch.long))

        result = train(
            wrapper,
            params,
            TinyDataset(),
            config,
            output,
            identity,
            loss,
            device=torch.device("cpu"),
            resume=resume,
            stop_after_updates=stop,
        )
        return {name: p.detach().clone() for name, p in params.items()}, result

    reference, full_state = run(tmp_path / "full")
    _, partial_state = run(tmp_path / "resumed", stop=2)
    assert partial_state["step"] == 2
    checkpoint = tmp_path / "resumed/checkpoints/latest.pt"
    assert read_checkpoint(checkpoint)["identity"] == identity
    resumed, resumed_state = run(tmp_path / "resumed", resume=checkpoint)
    assert {k: v for k, v in resumed_state.items() if k != "seconds_this_session"} == {
        k: v for k, v in full_state.items() if k != "seconds_this_session"
    }
    for name in reference:
        torch.testing.assert_close(resumed[name], reference[name], atol=0, rtol=0)
