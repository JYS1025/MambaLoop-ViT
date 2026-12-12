import copy
import importlib.util
from pathlib import Path

import pytest

from experiments.window_spectral.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def queue_module(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "spectral_queue", ROOT / "scripts/run_window_spectral_pilot.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pair_requires_matching_scope_init_and_training(queue_module):
    primary = load_config(queue_module.CONFIGS["primary"])
    control = load_config(queue_module.CONFIGS["k1"])
    queue_module.verify_pair(primary, control)
    wrong = copy.deepcopy(control)
    wrong["training"]["lora_lr"] *= 2
    with pytest.raises(ValueError, match="every setting"):
        queue_module.verify_pair(primary, wrong)
    wrong = copy.deepcopy(control)
    wrong["adapter"]["scope"] = "shared_attention"
    with pytest.raises(ValueError, match="every setting"):
        queue_module.verify_pair(primary, wrong)


def test_initial_checkpoint_survives_rolling_pruning(queue_module, tmp_path):
    source = tmp_path / "checkpoints/step_000000.pt"
    source.parent.mkdir()
    source.write_bytes(b"published-initial-checkpoint")
    queue_module.preserve_initial(tmp_path)
    source.unlink()
    assert (tmp_path / "initial.pt").read_bytes() == b"published-initial-checkpoint"
    source.write_bytes(b"later-file")
    queue_module.preserve_initial(tmp_path)
    assert (tmp_path / "initial.pt").read_bytes() == b"published-initial-checkpoint"
