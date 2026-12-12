import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_k1_100k import dependency_ready, verify_config_matches


def test_k1_waits_for_both_naive_training_and_final_evaluation():
    assert not dependency_ready({"status": "running", "stage": "final_evaluation"})
    for status in ["failed", "stopped"]:
        with pytest.raises(RuntimeError, match="will not start"):
            dependency_ready({"status": status})
    with pytest.raises(ValueError, match="final evaluation"):
        dependency_ready({"status": "complete", "completed_stages": {"train_100k": {}}})
    assert dependency_ready(
        {"status": "complete", "completed_stages": {"train_100k": {}, "final_evaluation": {}}}
    )


@pytest.mark.parametrize(
    "field,value", [("lora_lr", 1e-4), ("image_resolution", 256), ("gradient_accumulation", 16)]
)
def test_control_rejects_changes_to_the_matched_training_budget(field, value):
    original = json.loads((Path(__file__).resolve().parents[1] / "configs/gqa_naive_100k.json").read_text())
    verify_config_matches(original, original)
    changed = copy.deepcopy(original)
    changed[field] = value
    with pytest.raises(ValueError, match="exactly match"):
        verify_config_matches(changed, original)
