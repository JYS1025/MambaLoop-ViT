"""Provenance checks for continuation, development and reserved evaluation."""

import json
from pathlib import Path

from looped_vision.gqa_data import file_hash, read_manifest

DEFAULT = Path(__file__).with_name("default.json")


def configuration(path=DEFAULT):
    cfg = json.loads(Path(path).read_text())
    n, b = cfg["examples"], cfg["batch"]
    if n < 1 or b < 1 or n % b or not 0 < cfg["warmup"] < n // b:
        raise ValueError("Invalid update schedule")
    if not 0 <= cfg["grounding_weight"] or not cfg["lr"] > 0 or not 0 <= cfg["min_lr_ratio"] <= 1:
        raise ValueError("Invalid loss weight or learning rates")
    if any(m < 1 or m > n or m % b for m in cfg["milestones"]):
        raise ValueError("Milestones must fall on optimizer steps")
    return cfg


def records(cfg, role):
    root = Path(cfg["data"])
    summary = root / "selection.json"
    if file_hash(summary) != cfg["selection_sha256"]:
        raise ValueError("Unrecognized data selection or annotations")
    meta = json.loads(summary.read_text())
    if role == "dev":
        path = Path(cfg["dev"])
        expected = meta["dev_sha256"]
    elif role in ("train", "final"):
        path = root / (role + ".jsonl")
        expected = meta[role]["file_sha256"]
    else:
        raise ValueError(role)
    if file_hash(path) != expected:
        raise ValueError("Manifest changed")
    rows = read_manifest(path, role=role)
    if role == "train" and len(rows) < cfg["examples"]:
        raise ValueError("Insufficient continuation examples")
    if role != "train" and any("boxes" in r for r in rows):
        raise ValueError("Non-training split must never carry training boxes")
    return rows
