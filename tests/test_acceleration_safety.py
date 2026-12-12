"""Fail closed on tampered inputs and an occupied GPU during handoff."""

import fcntl
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import apply_acceleration
from performance_runtime import checked_plan, digest


def test_completed_artifact_and_frozen_source_are_both_guarded(tmp_path):
    source = tmp_path / "source.py"
    artifact = tmp_path / "checkpoint.pt"
    source.write_bytes(b"original source")
    artifact.write_bytes(b"saved model")
    protocol = {"bound_files": {str(source): digest(source)}}
    status = {"completed_stages": {"train_P0": {"artifact_sha256": {str(artifact): digest(artifact)}}}}
    apply_acceleration.verify_frozen_inputs(status, protocol)
    artifact.write_bytes(b"changed model")
    with pytest.raises(RuntimeError, match="Completed artifact"):
        apply_acceleration.verify_frozen_inputs(status, protocol)
    source.write_bytes(b"changed source")
    with pytest.raises(RuntimeError, match="Frozen input"):
        apply_acceleration.verify_frozen_inputs(status, protocol)


def test_benchmark_cannot_start_while_previous_process_holds_gpu_lock(tmp_path, monkeypatch):
    lock = tmp_path / "artifacts/locks/qwen35_gpu0.lock"
    lock.parent.mkdir(parents=True)
    monkeypatch.setattr(apply_acceleration, "ROOT", tmp_path)
    with lock.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(TimeoutError, match="release their lock"):
            apply_acceleration.wait_gpu_lock(timeout=0)
    apply_acceleration.wait_gpu_lock(timeout=0)


@pytest.mark.parametrize("changed", ["implementation", "evidence"])
def test_modified_validation_or_runtime_rejects_acceleration(tmp_path, changed):
    implementation = tmp_path / "optimized.py"
    evidence = tmp_path / "benchmark.json"
    implementation.write_text("validated code")
    evidence.write_text('{"predictions_match": true}')
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "format_version": 1,
                "validated": True,
                "implementation_sha256": {str(implementation): digest(implementation)},
                "benchmark": str(evidence),
                "benchmark_sha256": digest(evidence),
            }
        )
    )
    checked_plan(plan)
    (implementation if changed == "implementation" else evidence).write_text("modified")
    with pytest.raises(ValueError, match="changed"):
        checked_plan(plan)


def test_unvalidated_plan_rejected(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text('{"format_version": 1, "validated": false}')
    with pytest.raises(ValueError, match="completed real-model validation"):
        checked_plan(plan)
