#!/usr/bin/env python3
"""Reproduce an isolated K1 source workspace without changing an active Naive run."""

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=root / "artifacts/workspaces/gqa_k1_100k_seed42")
    parser.add_argument("--predecessor", type=Path, default=root / "artifacts/runs/gqa_naive_100k_seed42")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    if workspace.exists():
        raise FileExistsError("Preserve existing snapshots; choose a fresh --workspace")
    expected = json.loads((args.predecessor / "P1/experiment.json").read_text())["model"]["source_sha256"]
    actual = {p.name: sha(p) for p in (root / "src/looped_vision").glob("*.py")}
    if actual != expected:
        raise ValueError("Restore the predecessor's archived source before making a matched workspace")
    original = (root / "src/looped_vision/model_runtime.py").read_text()
    guard = 'if config["parallel_examples"] > 1 and case != "P1":\n        raise ValueError("Concurrent microbatch-one execution is validated for Naive P1 only")'
    if original.count(guard) != 1:
        raise ValueError("The expected runtime guard changed; no source was modified")
    (workspace / "scripts").mkdir(parents=True)
    shutil.copytree(root / "src", workspace / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    changed = original.replace(
        guard,
        'if config["parallel_examples"] > 1 and case not in {"P0", "P1"}:\n        raise ValueError("Concurrent examples require P0/P1 and queued numerical validation")',
    )
    (workspace / "src/looped_vision/model_runtime.py").write_text(changed)
    for name in ["upstream.lock.json", "requirements.lock.txt", "pyproject.toml", "THIRD_PARTY_NOTICES.txt"]:
        shutil.copy2(root / name, workspace / name)
    for path in (root / "scripts/k1_control").glob("*.py"):
        shutil.copy2(path, workspace / "scripts" / path.name)
    (workspace / "third_party").symlink_to(root / "third_party", target_is_directory=True)
    (workspace / ".venv").symlink_to(root / ".venv", target_is_directory=True)
    (workspace / "artifacts").mkdir()
    for name in ["checkpoints", "gqa_100k", "gqa_pilot", "gqa_preflight", "runs"]:
        (workspace / "artifacts" / name).symlink_to(root / "artifacts" / name, target_is_directory=True)
    origin = {
        "workspace": str(workspace),
        "original_source_sha256": actual,
        "changed_source_files": [
            "model_runtime.py: isolated P0 execution permission; numerical/resume validation mandatory before main training"
        ],
    }
    (workspace / "source_origin.json").write_text(json.dumps(origin, indent=2) + "\n")
    archive = workspace / "source_snapshot.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        files = [
            *sorted((workspace / "src/looped_vision").glob("*.py")),
            *sorted((workspace / "scripts").glob("*.py")),
            *[
                workspace / n
                for n in [
                    "upstream.lock.json",
                    "requirements.lock.txt",
                    "pyproject.toml",
                    "THIRD_PARTY_NOTICES.txt",
                    "source_origin.json",
                ]
            ],
        ]
        for path in files:
            tar.add(path, arcname=str(path.relative_to(workspace)), recursive=False)
        for name in [
            "scripts/run_k1_100k.py",
            "scripts/run_gqa_overnight.py",
            "scripts/prepare_k1_workspace.py",
            "configs/gqa_k1_100k.json",
            "docs/K1_100K.txt",
        ]:
            tar.add(root / name, arcname=name, recursive=False)
    print(workspace)


if __name__ == "__main__":
    main()
