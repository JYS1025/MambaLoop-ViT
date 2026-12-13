"""Compare an uninterrupted reference with a second training run at the same saved cursor."""

import argparse
import json
from pathlib import Path

import torch

from looped_vision.model_runtime import parameter_hash
from looped_vision.trainer import atomic_json

from .benchmark import equal


def trace(folder):
    state = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
    n = state["seen"] // state["identity"]["config"]["batch"]
    rows = (folder / "updates.jsonl").read_text().splitlines()
    if len(rows) < n:
        raise ValueError("Missing optimizer log")
    # A job may have advanced past the last atomic checkpoint before interruption.
    logs = [json.loads(row) for row in rows[:n]]
    for i, row in enumerate(logs, 1):
        if row["step"] != i:
            raise ValueError("Wrong step order")
        del row["seconds"], row["peak_gib"]
    if not logs or logs[-1]["seen"] != state["seen"]:
        raise ValueError("Invalid saved cursor")
    return state, logs


def compare(reference, candidate):
    state, logs = trace(reference)
    new, records = trace(candidate)
    # Only decoder execution machinery is allowed to differ.
    sources = [ck["identity"]["code"].pop("replay.py") for ck in (state, new)]
    equal(state, new)
    equal(logs, records)
    return {
        "identical": True,
        "questions": state["seen"],
        "steps": len(logs),
        "fields": list(state),
        "reference_replay_sha256": sources[0],
        "candidate_replay_sha256": sources[1],
        "heads_sha256": parameter_hash(state["heads"]),
        "compared_logs_except": ["seconds", "peak_gib"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = compare(args.reference, args.candidate)
    atomic_json(args.output, result)
    print(result)
