import importlib.util
import json
from pathlib import Path

import pytest
import torch

from looped_vision.gqa_data import file_hash
from looped_vision.model_runtime import DEFAULTS
from looped_vision.trainer import read_checkpoint

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def execution(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "spectral_exec", ROOT / "scripts/spectral_execution_runtime.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def plan_file(tmp_path, *, workers=2):
    evidence = tmp_path / "validation.json"
    evidence.write_text(
        json.dumps(
            {
                "status": "complete",
                "cases": {name: {"selected": {"accepted": True}} for name in ["primary", "k1"]},
            }
        )
    )
    implementation = tmp_path / "implementation.py"
    implementation.write_text("# verified implementation\n")
    path = tmp_path / "plan.json"
    path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "validated": True,
                "workers": workers,
                "cache_nf4": False,
                "selected": "selected",
                "validation": str(evidence),
                "validation_sha256": file_hash(evidence),
                "implementation_sha256": {str(implementation): file_hash(implementation)},
            }
        )
    )
    return path, evidence, implementation


def test_plan_rejects_changed_evidence_and_implementation(execution, tmp_path):
    path, evidence, implementation = plan_file(tmp_path)
    execution.checked_plan(path)
    initial = evidence.read_bytes()
    evidence.write_text("{}")
    with pytest.raises(ValueError, match="evidence changed"):
        execution.checked_plan(path)
    evidence.write_bytes(initial)
    implementation.write_text("# changed\n")
    with pytest.raises(ValueError, match="implementation changed"):
        execution.checked_plan(path)


def test_execution_override_preserves_reference_identity_and_lr(execution, tmp_path, monkeypatch):
    from experiments.window_spectral import cli
    from looped_vision import trainer

    captured = {}

    def reference_train(model, parameters, dataset, config, output, identity, loss_function, **kwargs):
        captured.update(config=config, identity=identity)
        return {"status": "test"}

    monkeypatch.setattr(cli, "train", reference_train)
    monkeypatch.setattr(trainer, "save_checkpoint", trainer.save_checkpoint)
    monkeypatch.setattr(trainer, "ParallelExampleBackward", trainer.ParallelExampleBackward)
    path, _, _ = plan_file(tmp_path)
    worker = execution.install_worker(path)
    model = torch.nn.Linear(2, 1)
    parameters = {"vision.weight": model.weight, "vision.bias": model.bias}
    config = {**DEFAULTS, "parallel_examples": 1}
    identity = {"family": "window_spectral_v1", "config": dict(config)}
    worker.train(model, parameters, [], config, tmp_path / "run", identity, lambda _: None)
    assert captured["identity"] is identity
    assert config["parallel_examples"] == identity["config"]["parallel_examples"] == 1
    assert captured["config"] == {**config, "parallel_examples": 2}
    optimizer = trainer.make_optimizer(parameters, config)
    scheduler = trainer.make_scheduler(optimizer, config, 10)
    rng_before = torch.get_rng_state().clone()
    checkpoint = tmp_path / "checkpoint.pt"
    trainer.save_checkpoint(checkpoint, parameters, optimizer, scheduler, {"step": 0}, identity)
    saved = read_checkpoint(checkpoint)
    assert saved["identity"] == identity
    assert saved["execution_policy"]["workers"] == 2
    assert saved["execution_policy"]["plan_sha256"] == file_hash(path)
    torch.testing.assert_close(saved["parameters"]["vision.weight"], model.weight, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), rng_before)


def test_unvalidated_concurrency_is_rejected(execution, tmp_path):
    path, _, _ = plan_file(tmp_path, workers=4)
    with pytest.raises(ValueError, match="Invalid execution policy"):
        execution.checked_plan(path)
