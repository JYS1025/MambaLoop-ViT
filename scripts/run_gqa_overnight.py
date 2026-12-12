#!/usr/bin/env python3
"""Bounded, locked single-GPU GQA experiment queue with persistent status."""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAINED = ["P0", "P1", "P2", "P3", "P4"]
FROZEN = ["F0", "F1", "F2", "F3"]


def now():
    return datetime.now(UTC).isoformat()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def save_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def gpu_state():
    output = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=15,
        )
        .strip()
        .splitlines()[0]
    )
    free, utilization = output.split(",")
    return {"free_mib": int(free.strip()), "utilization_percent": int(utilization.strip())}


def last_progress(path):
    path = Path(path)
    if not path.exists():
        return None
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 32768))
        lines = stream.read().splitlines()
    for line in reversed(lines):
        try:
            row = json.loads(line)
            return {k: row[k] for k in ["step", "epoch", "samples_seen", "answer_nll", "seconds"]}
        except (ValueError, KeyError):
            continue
    return None


@dataclass
class Stage:
    name: str
    command: list
    artifacts: list
    progress: str | None = None


class Supervisor:
    def __init__(self, output, *, poll=30, stage_hours=8, max_hours=36):
        self.output = Path(output).resolve()
        self.control = self.output / "control"
        self.control.mkdir(parents=True, exist_ok=True)
        (self.output / "logs").mkdir(exist_ok=True)
        self.poll, self.stage_seconds, self.max_seconds = poll, stage_hours * 3600, max_hours * 3600
        self.started = time.monotonic()
        self.child = self.lock = None
        self.bound = {}
        self.state = {"status": "starting", "pid": os.getpid(), "started_at": now(), "completed_stages": {}}

    def acquire(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = path.open("a+")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.lock.close()
            self.lock = None
            raise RuntimeError("Another experiment holds the GPU lock; no duplicate job started") from exc

    def persist(self):
        self.state["heartbeat_at"] = now()
        self.state["elapsed_seconds_this_attempt"] = time.monotonic() - self.started
        save_json(self.control / "status.json", self.state)

    def guard(self):
        for name, expected in self.bound.items():
            if not Path(name).is_file() or digest(name) != expected:
                raise RuntimeError(f"Frozen input/source changed: {name}")
        if shutil.disk_usage(self.output).free < 5 * 1024**3:
            raise RuntimeError("Less than 5GiB free disk; stopping the queue")
        if time.monotonic() - self.started > self.max_seconds:
            raise TimeoutError("Overall experiment time budget exceeded")

    def terminate_child(self):
        if self.child is None or self.child.poll() is not None:
            return
        try:
            os.killpg(self.child.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            self.child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(self.child.pid, signal.SIGKILL)
            self.child.wait(timeout=15)

    def execute(self, stage):
        self.guard()
        previous = self.state["completed_stages"].get(stage.name)
        if previous:
            for name, expected in previous["artifact_sha256"].items():
                if not Path(name).is_file() or digest(name) != expected:
                    raise RuntimeError(f"A completed artifact changed: {name}")
            return
        log_path = self.output / "logs" / f"{stage.name}.log"
        self.state.update(
            status="running", stage=stage.name, stage_started_at=now(), log=str(log_path), progress=None
        )
        self.persist()
        command = list(map(str, stage.command))
        save_json(self.control / f"{stage.name}.command.json", command)
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        begin = activity = time.monotonic()
        last_size, low_memory = -1, 0
        print(f"{now()} START {stage.name}", flush=True)
        with log_path.open("a") as log:
            log.write(f"\n{now()} supervisor attempt\n")
            log.flush()
            self.child = subprocess.Popen(
                command,
                cwd=ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(self.lock.fileno(),) if self.lock else (),
            )
            self.state["child_pid"] = self.child.pid
            try:
                while True:
                    self.guard()
                    if time.monotonic() - begin > self.stage_seconds:
                        raise TimeoutError(f"Stage {stage.name} exceeded its time budget")
                    if stage.progress:
                        self.state["progress"] = last_progress(stage.progress)
                    resources = gpu_state()
                    self.state["gpu"] = resources
                    self.state["disk_free_gib"] = shutil.disk_usage(self.output).free / 1024**3
                    size = log_path.stat().st_size
                    if size != last_size or resources["utilization_percent"] > 0:
                        activity, last_size = time.monotonic(), size
                    if time.monotonic() - activity > 90 * 60:
                        raise TimeoutError("No log/GPU activity for 90 minutes")
                    low_memory = low_memory + 1 if resources["free_mib"] < 1024 else 0
                    if low_memory >= 2:
                        raise RuntimeError("GPU free memory below 1GiB for two checks")
                    self.persist()
                    try:
                        code = self.child.wait(timeout=self.poll)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                if code:
                    raise RuntimeError(f"Stage {stage.name} exited with code {code}; inspect {log_path}")
            finally:
                self.terminate_child()
        self.guard()
        for path in stage.artifacts:
            if not Path(path).is_file():
                raise RuntimeError(f"Stage did not create its required artifact: {path}")
        self.state["completed_stages"][stage.name] = {
            "finished_at": now(),
            "seconds": time.monotonic() - begin,
            "artifact_sha256": {str(p): digest(p) for p in stage.artifacts},
        }
        self.state.pop("child_pid", None)
        self.persist()
        print(f"{now()} DONE {stage.name}", flush=True)


def check_training(output, config, counts):
    """Lock equal sample exposure, initial LoRA and optimizer schedule before final."""
    initial, orders, schedules = set(), set(), set()
    expected = math.ceil(counts["train"] / config["gradient_accumulation"]) * config["epochs"]
    for case in TRAINED:
        directory = output / case
        summary, identity = read_json(directory / "summary.json"), read_json(directory / "experiment.json")
        state = summary["state"]
        if (
            state["status"] != "complete"
            or state["step"] != expected
            or state["samples_seen"] != counts["train"] * config["epochs"]
        ):
            raise RuntimeError(f"Incomplete or unequal training budget: {case}")
        if identity["case"] != case or identity["config"] != config:
            raise RuntimeError(f"Wrong condition/configuration: {case}")
        initial.add(identity["model"]["initial_lora_sha256"])
        rows = [json.loads(s) for s in (directory / "training.jsonl").read_text().splitlines() if s.strip()]
        if len(rows) != expected or any(
            not math.isfinite(r["answer_nll"]) or not math.isfinite(r["gradient_norm_before_clip"])
            for r in rows
        ):
            raise RuntimeError(f"Invalid training trace: {case}")
        orders.add(hashlib.sha256(json.dumps([r["sample_ids"] for r in rows]).encode()).hexdigest())
        schedules.add(hashlib.sha256(json.dumps([r["learning_rates"][0] for r in rows]).encode()).hexdigest())
        dev = read_json(directory / f"dev_step_{expected:06d}.json")["metrics"]
        if dev["questions"] != counts["dev"] or dev["coverage"] != 1.0:
            raise RuntimeError(f"Incomplete development evaluation: {case}")
    if len(initial) != 1 or len(orders) != 1 or len(schedules) != 1:
        raise RuntimeError("Conditions differ in initialization, sample order or LoRA LR schedule")
    return {
        "identical_initial_lora": True,
        "identical_sample_order": True,
        "identical_lora_lr_schedule": True,
        "updates_per_case": expected,
        "all_development_predictions_present": True,
    }


def make_report(output, cases, counts):
    rows = []
    for case in cases:
        row = {"case": case, "dev_accuracy_fraction": "", "final_accuracy_fraction": ""}
        summary = output / case / "summary.json"
        if summary.exists():
            s = read_json(summary)
            row.update(
                updates=s["state"]["step"],
                trainable_parameters=s["trainable_parameters"],
                peak_reserved_gib=s["memory"]["peak_reserved_gib"],
            )
            devs = sorted((output / case).glob("dev_step_*.json"))
            if devs:
                row["dev_accuracy_fraction"] = read_json(devs[-1])["metrics"]["accuracy"]
        reference = output / "evaluations" / case / "dev.json"
        if case.startswith("F") and reference.exists():
            row.update(
                updates=0,
                trainable_parameters=0,
                dev_accuracy_fraction=read_json(reference)["metrics"]["accuracy"],
            )
        final = output / "evaluations" / case / "final.json"
        if final.exists():
            result = read_json(final)
            if result["metrics"]["questions"] != counts["final"] or result["metrics"]["coverage"] != 1.0:
                raise RuntimeError(f"Incomplete final predictions: {case}")
            row.update(
                final_accuracy_fraction=result["metrics"]["accuracy"],
                final_nll=result["metrics"]["answer_nll"],
                final_evaluation_seconds=result["seconds"],
            )
        rows.append(row)
    columns = [
        "case",
        "updates",
        "trainable_parameters",
        "dev_accuracy_fraction",
        "final_accuracy_fraction",
        "final_nll",
        "peak_reserved_gib",
        "final_evaluation_seconds",
    ]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(output / "results.csv", stream.getvalue())
    save_json(
        output / "results.json", {"scope": "Single seed pilot; no architectural novelty claim", "rows": rows}
    )
    comparisons = []
    for path in sorted((output / "comparisons").glob("*.json")):
        value = read_json(path)
        comparisons.append(
            f"{path.stem}: difference={value['difference_a_minus_b']:.6f}, image CI95={value['ci95']}"
        )
    text = (
        "Qwen3.5-2B GQA pilot\nUpdated: "
        + now()
        + "\n\n"
        + stream.getvalue()
        + "\n"
        + "\n".join(comparisons)
        + "\n\nAccuracy is official-criterion GQA QA-average exact string match.\n"
        "Image bootstrap intervals are conditional on these checkpoints, not training-seed variance.\n"
        "This one-seed pilot does not isolate gate capacity/memory or demonstrate Mamba benefits.\n"
        "Full status and errors: control/status.json. Commands and logs are retained.\n"
    )
    atomic_text(output / "REPORT.txt", text)


def run(args):
    output, config_path, preflight = args.output.resolve(), args.config.resolve(), args.preflight.resolve()
    if args.status:
        print(json.dumps(read_json(output / "control/status.json"), indent=2))
        return
    supervisor = Supervisor(
        output, poll=args.poll_seconds, stage_hours=args.stage_hours, max_hours=args.max_hours
    )
    supervisor.acquire(ROOT / "artifacts/locks/qwen35_gpu0.lock")
    active = False
    try:
        ready, validation = (
            read_json(preflight / "readiness.json"),
            read_json(preflight / "input_validation.json"),
        )
        config = ready["config"]
        if args.seed != config["seed"] or config["epochs"] != 1:
            raise ValueError("This locked overnight pilot uses the verified seed and one epoch")
        counts = {
            "train": validation["splits"]["train"]["questions"],
            "dev": validation["splits"]["dev"]["questions"],
            "final": validation["final"]["questions"],
        }
        cases = TRAINED + (FROZEN if args.frozen_references else [])
        final_manifest = Path(config["train_manifest"]).with_name("final.jsonl")
        files = [
            config_path,
            ROOT / "upstream.lock.json",
            ROOT / "requirements.lock.txt",
            preflight / "readiness.json",
            preflight / "input_validation.json",
            preflight / "gpu_preflight.json",
            Path(config["model_path"]) / "research_provenance.json",
            Path(config["train_manifest"]),
            Path(config["dev_manifest"]),
            final_manifest,
        ]
        files += sorted((ROOT / "src/looped_vision").glob("*.py"))
        bound = {str(p): digest(p) for p in files}
        protocol = {
            "config": config,
            "counts": counts,
            "cases": cases,
            "seed": args.seed,
            "final_evaluation": args.final_evaluation,
            "selection": "Highest epoch dev accuracy; exactly one epoch, same budget for all five conditions",
            "final_rule": "Only after all five complete and common initialization/order/LR checks pass; no retuning",
            "comparisons": {"primary": "P4-P1", "utility": "P4-P0", "secondary": ["P4-P2", "P4-P3"]},
            "bootstrap": {"unit": "paired image cluster", "repeats": 2000, "seed": args.seed},
            "bound_files": bound,
        }
        plan_path = supervisor.control / "protocol.json"
        if plan_path.exists():
            if not args.resume or read_json(plan_path) != protocol:
                raise RuntimeError("Existing experiment: use --resume with its identical protocol")
            previous = read_json(supervisor.control / "status.json")
            supervisor.state["completed_stages"] = previous["completed_stages"]
        else:
            save_json(plan_path, protocol)
            for p in files:
                relative = p.relative_to(ROOT)
                target = supervisor.control / "snapshot" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, target)
            shutil.copyfile(__file__, supervisor.control / "supervisor_snapshot.py")
        supervisor.bound = bound
        supervisor.state.update(
            status="running",
            policy={
                "max_hours": args.max_hours,
                "stage_hours": args.stage_hours,
                "failure": "stop; no automatic hyperparameter/precision changes or blind retries",
            },
            protocol=str(plan_path),
        )
        supervisor.persist()
        active = True

        def stop(_signal, _frame):
            raise KeyboardInterrupt("Supervisor received stop signal")

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        python = str(ROOT / ".venv/bin/python")
        cli = [python, "-m", "looped_vision.train_vqa"]
        check = [
            python,
            ROOT / "scripts/preflight_gqa.py",
            "--config",
            config_path,
            "--output",
            preflight,
            "--verify-ready",
        ]
        supervisor.execute(Stage("readiness", check, []))
        if gpu_state()["free_mib"] < 8192:
            raise RuntimeError("Less than 8GiB free GPU memory before starting")
        for case in TRAINED:
            directory = output / case
            command = cli + [
                "train",
                "--config",
                config_path,
                "--case",
                case,
                "--seed",
                str(args.seed),
                "--output",
                directory,
            ]
            checkpoint = directory / "checkpoints/latest.pt"
            if checkpoint.exists():
                command += ["--resume", checkpoint]
            supervisor.execute(Stage(f"verify_{case}", check, []))
            supervisor.execute(
                Stage(
                    f"train_{case}",
                    command,
                    [
                        directory / "summary.json",
                        directory / "checkpoints/latest.pt",
                        directory / "checkpoints/best.pt",
                    ],
                    str(directory / "training.jsonl"),
                )
            )
            make_report(output, cases, counts)
        consistency = check_training(output, config, counts)
        save_json(supervisor.control / "training_consistency.json", consistency)

        for case in FROZEN if args.frozen_references else []:
            target = output / "evaluations" / case / "dev.json"
            supervisor.execute(
                Stage(
                    f"dev_{case}",
                    cli
                    + [
                        "evaluate",
                        "--config",
                        config_path,
                        "--case",
                        case,
                        "--manifest",
                        config["dev_manifest"],
                        "--role",
                        "dev",
                        "--output",
                        target,
                    ],
                    [target, target.with_suffix(".gqa_predictions.json")],
                )
            )
            make_report(output, cases, counts)
        for case in ["P1", "P2", "P3", "P4"]:
            directory = output / "gates" / case
            supervisor.execute(
                Stage(
                    f"gates_{case}",
                    cli
                    + [
                        "analyze",
                        "--checkpoint",
                        output / case / "checkpoints/best.pt",
                        "--manifest",
                        config["dev_manifest"],
                        "--limit",
                        "8",
                        "--output",
                        directory,
                    ],
                    [directory / "analysis.json"],
                )
            )
        if args.final_evaluation:
            supervisor.execute(Stage("verify_before_final", check, []))
            check_training(output, config, counts)
            save_json(
                supervisor.control / "final_policy_confirmation.json",
                {"locked_at": now(), "protocol": str(plan_path), **consistency},
            )
            for case in cases:
                target = output / "evaluations" / case / "final.json"
                command = cli + [
                    "evaluate",
                    "--manifest",
                    final_manifest,
                    "--role",
                    "final",
                    "--output",
                    target,
                ]
                command += (
                    ["--checkpoint", output / case / "checkpoints/best.pt"]
                    if case in TRAINED
                    else ["--config", config_path, "--case", case]
                )
                supervisor.execute(
                    Stage(f"final_{case}", command, [target, target.with_suffix(".gqa_predictions.json")])
                )
                make_report(output, cases, counts)
            for other in ["P1", "P0", "P2", "P3"]:
                target = output / "comparisons" / f"P4_minus_{other}.json"
                supervisor.execute(
                    Stage(
                        f"compare_P4_{other}",
                        cli
                        + [
                            "compare",
                            "--manifest",
                            final_manifest,
                            "--a",
                            output / "evaluations/P4/final.json",
                            "--b",
                            output / f"evaluations/{other}/final.json",
                            "--seed",
                            str(args.seed),
                            "--repeats",
                            "2000",
                            "--output",
                            target,
                        ],
                        [target],
                    )
                )
        make_report(output, cases, counts)
        supervisor.state.update(status="complete", finished_at=now(), stage=None, progress=None)
        supervisor.persist()
    except BaseException as exc:
        supervisor.terminate_child()
        if active:
            supervisor.state.update(
                status="stopped" if isinstance(exc, KeyboardInterrupt) else "failed",
                error=f"{type(exc).__name__}: {exc}",
                finished_at=now(),
            )
            supervisor.persist()
        raise
    finally:
        if supervisor.lock:
            supervisor.lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/runs/gqa_pilot_seed42")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/gqa_pilot.json")
    parser.add_argument("--preflight", type=Path, default=ROOT / "artifacts/gqa_preflight")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--final-evaluation", action="store_true")
    parser.add_argument("--frozen-references", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=30)
    parser.add_argument("--stage-hours", type=float, default=8)
    parser.add_argument("--max-hours", type=float, default=36)
    args = parser.parse_args()
    if not 5 <= args.poll_seconds <= 60 or not 0 < args.stage_hours <= args.max_hours <= 48:
        parser.error("Use poll 5–60 seconds and positive stage/overall budgets <=48h")
    run(args)


if __name__ == "__main__":
    main()
