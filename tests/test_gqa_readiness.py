import json

import pytest
from PIL import Image

from looped_vision.gqa_data import audit_manifests, file_hash, object_hash, read_manifest
from scripts import preflight_gqa


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    config, manifests = {}, {}
    for i, (role, split) in enumerate([("train", "train"), ("dev", "val"), ("final", "testdev")]):
        image = tmp_path / f"{role}.png"
        Image.new("RGB", (16, 16), (i * 50, 20, 10)).save(image)
        row = {
            "id": role,
            "image_id": role,
            "image": str(image),
            "question": "Color?",
            "answer": "red",
            "dataset": "gqa",
            "is_balanced": True,
            "source_split": split,
            "image_sha256": file_hash(image),
        }
        path = tmp_path / f"{role}.jsonl"
        path.write_text(json.dumps(row) + "\n")
        manifests[role] = path
        if role != "final":
            config[role + "_manifest"] = str(path)
    audit = audit_manifests(**{s: read_manifest(p, role=s) for s, p in manifests.items()})
    validation = {
        "splits": audit,
        "manifest_file_sha256": {s: file_hash(p) for s, p in manifests.items()},
    }
    (tmp_path / "input_validation.json").write_text(json.dumps(validation))
    (tmp_path / "gpu_preflight.json").write_text('{"passed": true}')
    source = tmp_path / "src/looped_vision/example.py"
    source.parent.mkdir(parents=True)
    source.write_text("# verified training source\n")
    monkeypatch.setattr(preflight_gqa, "ROOT", tmp_path)
    (tmp_path / "readiness.json").write_text(
        json.dumps(
            {
                "status": "ready",
                "config_sha256": object_hash(config),
                "source_sha256": {"example.py": file_hash(source)},
                "data_validation_sha256": file_hash(tmp_path / "input_validation.json"),
                "gpu_preflight_sha256": file_hash(tmp_path / "gpu_preflight.json"),
            }
        )
    )
    return config, tmp_path


def test_ready_lock_accepts_identical_prepared_inputs(prepared):
    config, path = prepared
    preflight_gqa.verify_ready(config, path)


@pytest.mark.parametrize("mutation", ["config", "source", "image", "manifest", "evidence"])
def test_ready_lock_rejects_changes_before_main_training(prepared, mutation):
    config, path = prepared
    if mutation == "config":
        config["image_resolution"] = 512
    elif mutation == "source":
        (path / "src/looped_vision/example.py").write_text("# changed implementation\n")
    elif mutation == "image":
        Image.new("RGB", (16, 16), "blue").save(path / "train.png")
    elif mutation == "manifest":
        with (path / "train.jsonl").open("a") as stream:
            stream.write("\n")
    else:
        (path / "gpu_preflight.json").write_text('{"changed": true}')
    with pytest.raises(ValueError):
        preflight_gqa.verify_ready(config, path)
