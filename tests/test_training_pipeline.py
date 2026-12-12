import copy
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset

from looped_vision.evaluation import paired_image_bootstrap, score_predictions
from looped_vision.gates import ScalarGate
from looped_vision.gqa_data import EpochOrder, audit_manifests, prepare_gqa, read_manifest
from looped_vision.model_runtime import DEFAULTS
from looped_vision.trainer import read_checkpoint, train


def seed(value=42):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


class ToyDataset(Dataset):
    def __init__(self, size=5):
        self.x = torch.randn(size, 2, generator=torch.Generator().manual_seed(9))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return {"id": str(index), "x": self.x[index], "y": self.x[index].sum().reshape(1)}


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.prefix = nn.Linear(2, 2).requires_grad_(False)
        self.dropout = nn.Dropout(0.3)
        self.adapter = nn.Linear(2, 1)

    def forward(self, x):
        return self.adapter(self.dropout(self.prefix(x)))


def trainer_config(**changes):
    return {
        **DEFAULTS,
        "num_workers": 0,
        "pin_memory": False,
        "epochs": 2,
        "gradient_accumulation": 2,
        "lora_lr": 0.01,
        "warmup_ratio": 0.2,
        "save_interval": 1,
        "eval_interval": 1,
        **changes,
    }


def toy_run(path, *, resume=None, stop=None, identity=None):
    seed()
    model = ToyModel()
    params = {"vision." + n: p for n, p in model.adapter.named_parameters()}
    config = trainer_config()

    def loss(item):
        factor = 0.5 + random.random() + np.random.random()
        return (model(item["x"]) * factor - item["y"]).square().mean()

    def validation(_state):
        model.eval()
        torch.rand(11)
        random.random()
        np.random.random()
        return {"accuracy": 0.5}

    result = train(
        model,
        params,
        ToyDataset(),
        config,
        path,
        identity or {"config": config},
        loss,
        device=torch.device("cpu"),
        resume=resume,
        stop_after_updates=stop,
        validate=validation,
        evaluate_epoch=validation,
    )
    return model, result


def test_checkpoint_resume_preserves_next_batch_rng_optimizer_and_schedule(tmp_path):
    reference, result = toy_run(tmp_path / "full")
    _, partial = toy_run(tmp_path / "resumed", stop=2)
    assert partial["step"] == 2 and partial["next_sample"] == 4
    resumed, state = toy_run(tmp_path / "resumed", resume=tmp_path / "resumed/checkpoints/latest.pt")
    assert state["status"] == result["status"] == "complete"
    assert state["samples_seen"] == 10 and state["step"] == 6
    for p, q in zip(reference.parameters(), resumed.parameters()):
        torch.testing.assert_close(p, q, atol=0, rtol=0)
    rows = [
        [json.loads(line) for line in (tmp_path / d / "training.jsonl").read_text().splitlines()]
        for d in ["full", "resumed"]
    ]
    for a, b in zip(*rows):
        for key in ["sample_ids", "answer_nll", "learning_rates", "next_sample", "epoch"]:
            assert a[key] == b[key]
    checkpoint = read_checkpoint(tmp_path / "resumed/checkpoints/best.pt")
    assert checkpoint["state"]["best_dev_accuracy"] == 0.5


def test_resume_rejects_changed_experiment(tmp_path):
    toy_run(tmp_path, stop=1)
    with pytest.raises(ValueError, match="differs"):
        toy_run(tmp_path, resume=tmp_path / "checkpoints/latest.pt", identity={"different": True})


def test_mid_epoch_accuracy_milestones_preserve_rng_and_keep_checkpoints(tmp_path):
    def run(directory, milestones):
        seed()
        model = ToyModel()
        parameters = {"vision." + n: p for n, p in model.adapter.named_parameters()}
        calls = []

        def evaluate(state):
            calls.append(state["samples_seen"])
            torch.rand(17)
            random.random()
            return {"accuracy": state["samples_seen"] / 10}

        config = trainer_config(
            epochs=1, eval_interval=0, save_interval=10, dev_accuracy_samples_seen=milestones
        )
        train(
            model,
            parameters,
            ToyDataset(),
            config,
            directory,
            {},
            lambda item: (model(item["x"]) - item["y"]).square().mean(),
            device=torch.device("cpu"),
            evaluate_epoch=evaluate,
        )
        return model, calls

    original, _ = run(tmp_path / "original", [])
    actual, calls = run(tmp_path / "milestones", [2, 4])
    assert calls == [2, 4, 5]
    for p, q in zip(original.parameters(), actual.parameters(), strict=True):
        torch.testing.assert_close(p, q, atol=0, rtol=0)
    for count in [2, 4]:
        checkpoint = read_checkpoint(tmp_path / f"milestones/checkpoints/samples_{count:07d}.pt")
        assert checkpoint["state"]["samples_seen"] == count
    assert read_checkpoint(tmp_path / "milestones/checkpoints/best.pt")["state"]["best_dev_accuracy"] == 0.5


def test_partial_accumulation_equals_full_batch_mean(tmp_path):
    seed()
    model = nn.Linear(2, 1)
    reference = copy.deepcopy(model)
    data = ToyDataset(3)
    config = trainer_config(
        epochs=1, gradient_accumulation=8, warmup_ratio=0.0, weight_decay=0.0, gradient_clip=1e6
    )
    params = {"vision." + n: p for n, p in model.named_parameters()}
    train(
        model,
        params,
        data,
        config,
        tmp_path,
        {},
        lambda item: (model(item["x"]) - item["y"]).square().mean(),
        device=torch.device("cpu"),
    )
    optimizer = torch.optim.AdamW(
        reference.parameters(), lr=config["lora_lr"], betas=tuple(config["betas"]), weight_decay=0
    )
    (reference(data.x).squeeze(-1) - data.x.sum(-1)).square().mean().backward()
    optimizer.step()
    for p, q in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(p, q)


def test_scalar_gate_is_global_bounded_and_learnable():
    x = torch.randn(12, 16)
    fixed, learned = ScalarGate(), ScalarGate(learnable=True)
    g, _ = fixed(x, x)
    h, _ = learned(x, x)
    torch.testing.assert_close(g, h)
    assert not list(fixed.parameters()) and learned.logit.numel() == 1
    optimizer = torch.optim.SGD(learned.parameters(), lr=1)
    h.sum().backward()
    optimizer.step()
    changed, _ = learned(x, x)
    assert torch.all((0 < changed) & (changed < 1))
    assert changed[0] != h[0]
    assert torch.equal(changed, changed[0].expand_as(changed))


def qa(index, image="a", answer="red"):
    return {"id": str(index), "image_id": image, "answer": answer, "types": {"semantic": "attr"}}


def test_gqa_uses_exact_answers_and_strict_prediction_coverage():
    records = [qa(1), qa(2)]
    predictions = [{"questionId": "1", "prediction": "red"}, {"questionId": "2", "prediction": "Red."}]
    assert score_predictions(records, predictions)["accuracy"] == 0.5
    for bad in [predictions[:1], predictions + predictions[:1]]:
        with pytest.raises(ValueError):
            score_predictions(records, bad)


def test_cluster_bootstrap_preserves_qa_weighting():
    records = [qa(i, "large" if i < 9 else "small") for i in range(10)]
    a = [{"questionId": str(i), "prediction": "red" if i < 9 else "blue"} for i in range(10)]
    b = [{"questionId": str(i), "prediction": "blue"} for i in range(10)]
    result = paired_image_bootstrap(records, a, b, repeats=200, seed=42)
    assert result["difference_a_minus_b"] == 0.9
    assert result["images"] == 2
    assert result["ci95"] == [0.0, 1.0]
    assert result == paired_image_bootstrap(records, a, b, repeats=200, seed=42)


def test_prefetch_cannot_advance_the_resume_cursor():
    original = list(EpochOrder(11, 42, epoch=3))
    iterator = iter(EpochOrder(11, 42, epoch=3, start=4))
    next(iterator)
    next(iterator)
    assert list(EpochOrder(11, 42, epoch=3, start=4)) == original[4:]


def test_manifest_hash_catches_same_image_with_different_ids(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGB", (16, 16), "red").save(a)
    b.write_bytes(a.read_bytes())
    train_record = {**qa(1, "one"), "image": str(a)}
    dev_record = {**qa(2, "two"), "image": str(b)}
    with pytest.raises(ValueError, match="content overlap"):
        audit_manifests(train=[train_record], dev=[dev_record])


def test_prepare_gqa_reserves_all_final_images(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    for i in range(6):
        Image.new("RGB", (16, 16), (i * 30, 0, 0)).save(images / f"{i}.jpg")

    def annotations(name, ids):
        path = tmp_path / name
        path.write_text(
            json.dumps(
                {
                    f"{name}-{i}": {
                        "imageId": str(i),
                        "question": "Color?",
                        "answer": "red",
                        "isBalanced": True,
                    }
                    for i in ids
                }
            )
        )
        return str(path)

    arguments = SimpleNamespace(
        test_questions=annotations("test_balanced.json", [0, 1]),
        dev_questions=annotations("val_balanced.json", [0, 1, 2, 3]),
        train_questions=annotations("train_balanced.json", list(range(6))),
        images=str(images),
        output=str(tmp_path / "selected"),
        test_size=1,
        dev_size=1,
        train_size=2,
        seed=42,
        plan_only=False,
    )
    prepare_gqa(arguments)
    train_records = read_manifest(Path(arguments.output) / "train.jsonl", role="train")
    dev_records = read_manifest(Path(arguments.output) / "dev.jsonl", role="dev")
    assert not {r["image_id"] for r in train_records + dev_records} & {"0", "1"}
    assert (Path(arguments.output) / "selection.json").is_file()


def test_actual_processor_encodes_image_once_without_answer_in_prompt(tmp_path, monkeypatch):
    from transformers import AutoProcessor

    from looped_vision.data import prepare_vqa

    model_path = Path(__file__).resolve().parents[1] / "artifacts/checkpoints/Qwen3.5-2B"
    if not (model_path / "tokenizer_config.json").exists():
        pytest.skip("Pinned local processor assets are not present")
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    calls = []
    original = processor.image_processor.preprocess

    def count(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(processor.image_processor, "preprocess", count)
    path = tmp_path / "image.png"
    Image.new("RGB", (64, 64), "red").save(path)
    row = {"image": str(path), "question": "What color?", "answer": "red"}
    full, prompt = prepare_vqa(processor, row, 128, torch.device("cpu"))
    assert len(calls) == 1
    assert full["pixel_values"].data_ptr() == prompt["pixel_values"].data_ptr()
    assert "labels" not in prompt
    _, changed = prepare_vqa(
        processor, {**row, "answer": "a very different target"}, 128, torch.device("cpu")
    )
    for key in prompt:
        torch.testing.assert_close(prompt[key], changed[key], rtol=0, atol=0)
