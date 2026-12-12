import json
import sys

import pytest

from scripts import run_gqa_overnight as overnight


@pytest.fixture
def supervisor(tmp_path, monkeypatch):
    monkeypatch.setattr(overnight, "gpu_state", lambda: {"free_mib": 16000, "utilization_percent": 0})
    runner = overnight.Supervisor(tmp_path / "run", poll=0.05)
    runner.acquire(tmp_path / "gpu.lock")
    try:
        yield runner
    finally:
        runner.terminate_child()
        runner.lock.close()


def test_gpu_lock_rejects_a_second_supervisor(supervisor, tmp_path):
    another = overnight.Supervisor(tmp_path / "another")
    with pytest.raises(RuntimeError, match="GPU lock"):
        another.acquire(tmp_path / "gpu.lock")


def test_stage_resumes_without_duplicate_execution_and_checks_artifact(supervisor):
    marker = supervisor.output / "marker.json"
    code = "from pathlib import Path; import sys; p=Path(sys.argv[1]); p.write_text('done')"
    stage = overnight.Stage("toy", [sys.executable, "-c", code, marker], [marker])
    supervisor.execute(stage)
    assert marker.read_text() == "done"
    first = marker.stat().st_mtime_ns
    supervisor.execute(stage)
    assert marker.stat().st_mtime_ns == first
    status = json.loads((supervisor.control / "status.json").read_text())
    assert "toy" in status["completed_stages"]
    marker.write_text("modified")
    with pytest.raises(RuntimeError, match="artifact changed"):
        supervisor.execute(stage)


def test_failed_child_is_not_retried_or_marked_complete(supervisor):
    stage = overnight.Stage("bad", [sys.executable, "-c", "raise SystemExit(7)"], [])
    with pytest.raises(RuntimeError, match="code 7"):
        supervisor.execute(stage)
    assert "bad" not in supervisor.state["completed_stages"]
    assert supervisor.child.poll() == 7


def test_timeout_terminates_only_the_child_process_group(supervisor):
    supervisor.stage_seconds = 0.2
    stage = overnight.Stage("slow", [sys.executable, "-c", "import time; time.sleep(30)"], [])
    with pytest.raises(TimeoutError, match="time budget"):
        supervisor.execute(stage)
    assert supervisor.child.poll() is not None
    assert "slow" not in supervisor.state["completed_stages"]


def test_source_change_stops_before_spawning_a_job(supervisor):
    source = supervisor.output / "source.py"
    source.write_text("original")
    supervisor.bound = {str(source): overnight.digest(source)}
    source.write_text("changed")
    with pytest.raises(RuntimeError, match="Frozen input/source changed"):
        supervisor.execute(overnight.Stage("never", [sys.executable, "-c", "pass"], []))
    assert supervisor.child is None


def test_stage_does_not_precreate_training_output(supervisor):
    train_dir = supervisor.output / "P0"
    checkpoint = train_dir / "checkpoints/latest.pt"
    code = (
        "import sys; from pathlib import Path; p=Path(sys.argv[1]); "
        "assert not p.parent.parent.exists(); p.parent.mkdir(parents=True); p.write_text('checkpoint')"
    )
    supervisor.execute(overnight.Stage("fresh", [sys.executable, "-c", code, checkpoint], [checkpoint]))
    assert checkpoint.read_text() == "checkpoint"
