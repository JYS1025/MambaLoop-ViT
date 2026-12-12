import copy
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from experiments.window_spectral.config import load_config
from looped_vision.model_runtime import DEFAULTS, seed_all
from looped_vision.trainer import train

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def staged(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "staged_queue", ROOT / "scripts/run_window_spectral_staged.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_100k_horizon_is_matched_and_differs_from_10k_pilot(staged):
    primary, control = [load_config(staged.CONFIGS[name]) for name in ["primary", "k1"]]
    staged.verify_pair(primary, control)
    assert primary["train_limit"] // primary["training"]["gradient_accumulation"] == 12500
    assert primary["training"]["warmup_ratio"] * 12500 == 375
    wrong = copy.deepcopy(control)
    wrong["train_limit"] = 10000
    with pytest.raises(ValueError, match="every setting"):
        staged.verify_pair(primary, wrong)


def test_stage_artifacts_are_immutable_across_later_resume(staged, tmp_path):
    files = staged.phase_artifacts(tmp_path, 10000)
    assert files[0].name == "samples_0010000.pt"
    assert files[1].name == "dev_step_001250.json"
    assert all(path.name not in {"latest.pt", "best.pt", "summary.json"} for path in files)


def test_continuation_requires_existing_review_results(staged, tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["staged", "--continue-100k", "--output", str(tmp_path)])
    with pytest.raises(ValueError, match="requires --resume"):
        staged.main()
    monkeypatch.setattr("sys.argv", ["staged", "--continue-100k", "--resume", "--output", str(tmp_path)])
    with pytest.raises(ValueError, match="Review results must exist"):
        staged.main()
    assert not (tmp_path / "control").exists()


class Examples:
    def __len__(self):
        return 20

    def __getitem__(self, index):
        x = torch.tensor([index / 20, 1.0])
        return {"id": str(index), "x": x, "y": x.sum()}


def test_pause_at_review_boundary_preserves_full_horizon_trajectory(tmp_path):
    def run(directory, stop=None, resume=None):
        seed_all(42)
        model = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.Dropout(0.2), torch.nn.Linear(4, 1))
        parameters = {"vision." + name: parameter for name, parameter in model.named_parameters()}
        config = {
            **DEFAULTS,
            "epochs": 1,
            "gradient_accumulation": 2,
            "num_workers": 0,
            "pin_memory": False,
            "lora_lr": 1e-3,
            "warmup_ratio": 0.3,
            "eval_interval": 0,
            "save_interval": 10,
            "dev_accuracy_samples_seen": [],
        }
        result = train(
            model,
            parameters,
            Examples(),
            config,
            directory,
            {"config": config},
            lambda item: (model(item["x"]).squeeze() - item["y"]).square(),
            device=torch.device("cpu"),
            resume=resume,
            stop_after_updates=stop,
        )
        return model, result

    expected, _ = run(tmp_path / "continuous")
    _, partial = run(tmp_path / "staged", stop=4)
    assert partial["samples_seen"] == 8 and partial["epoch"] == 0
    restored, final = run(tmp_path / "staged", resume=tmp_path / "staged/checkpoints/latest.pt")
    assert final["samples_seen"] == 20 and final["status"] == "complete"
    for a, b in zip(expected.parameters(), restored.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    traces = [
        [json.loads(line) for line in (tmp_path / name / "training.jsonl").read_text().splitlines()]
        for name in ["continuous", "staged"]
    ]
    for a, b in zip(*traces):
        for key in ["sample_ids", "answer_nll", "learning_rates"]:
            assert a[key] == b[key]
