import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def continuation(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "spectral_continuation", ROOT / "scripts/continue_window_spectral_staged.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("status", ["failed", "stopped"])
def test_failed_predecessor_never_restarts(continuation, status):
    with pytest.raises(RuntimeError, match="cancelled"):
        continuation.ready_for_continuation({"status": status}, True)


def test_both_prefixes_and_saved_comparison_are_required(continuation):
    assert not continuation.ready_for_continuation({"status": "running"}, False)
    state = {"status": "awaiting_review", "completed_stages": {"primary_to_10000": {}}}
    with pytest.raises(ValueError, match="Both"):
        continuation.ready_for_continuation(state, True)
    state["completed_stages"]["k1_to_10000"] = {}
    with pytest.raises(ValueError, match="comparison"):
        continuation.ready_for_continuation(state, False)
    assert continuation.ready_for_continuation(state, True)
    assert not continuation.ready_for_continuation({"status": "complete"}, True)
