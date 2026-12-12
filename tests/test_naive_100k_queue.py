import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_naive_100k


def test_old_or_incomplete_dataset_provenance_cannot_release_training(tmp_path, monkeypatch):
    monkeypatch.setattr(run_naive_100k, "ROOT", tmp_path)
    root = tmp_path / "artifacts"
    dataset = root / "datasets/gqa_100k"
    manifests = root / "gqa_100k"
    dataset.mkdir(parents=True)
    manifests.mkdir()
    provenance = dataset / "provenance.json"
    selection = manifests / "selection.json"
    selection.write_text(json.dumps({"plan_only": False}))
    info = {
        "completed_at": "previous run",
        "selected_split_sizes": {"train": 10000, "dev": 1000, "final": 2000},
    }
    provenance.write_text(json.dumps(info))
    assert not run_naive_100k.data_ready()
    info["selected_split_sizes"]["train"] = 100000
    provenance.write_text(json.dumps(info))
    selection.write_text(json.dumps({"plan_only": True}))
    assert not run_naive_100k.data_ready()
    selection.write_text(json.dumps({"plan_only": False}))
    assert run_naive_100k.data_ready()


def test_optional_kernel_installation_blocks_the_fixed_reference_run(monkeypatch):
    monkeypatch.setattr(run_naive_100k.importlib.util, "find_spec", lambda _name: None)
    run_naive_100k.guard_reference_environment()
    monkeypatch.setattr(
        run_naive_100k.importlib.util, "find_spec", lambda name: object() if name == "fla" else None
    )
    with pytest.raises(RuntimeError, match="Unvalidated optional kernel"):
        run_naive_100k.guard_reference_environment()
