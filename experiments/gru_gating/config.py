"""Strict GRU configuration layered on the existing experiment validations."""

import json
import math
import tempfile
from pathlib import Path

from experiments.window_spectral.config import load_config as load_reference_config


def load_config(path):
    raw = json.loads(Path(path).read_text())
    gate = raw.pop("gate", None)
    if not isinstance(gate, dict) or set(gate) != {"kind", "width", "bias", "update_bias"}:
        raise ValueError("Gate requires kind/width/bias/update_bias")
    if gate["kind"] != "gru" or type(gate["width"]) is not int or gate["width"] < 1:
        raise ValueError("Expected a GRU gate with positive integer width")
    if any(
        type(gate[key]) not in (int, float) or not math.isfinite(gate[key]) for key in ("bias", "update_bias")
    ):
        raise ValueError("Gate biases must be finite numbers")
    with tempfile.TemporaryDirectory() as directory:
        temporary = Path(directory) / "reference.json"
        temporary.write_text(json.dumps(raw))
        config = load_reference_config(temporary)
    if config["loop"]["loops"] < 2:
        raise ValueError("GRU training requires K>=2; K=1 bypasses the gate")
    return {**config, "gate": dict(gate)}
