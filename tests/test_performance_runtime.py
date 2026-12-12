"""Protect batching boundaries and the original question-weighted objective."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from performance_runtime import collate_visual, evaluate_batched, question_losses

from looped_vision.training import answer_token_loss


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 5)

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


class ToyModel(nn.Module):
    def __init__(self, *, ambiguous=False):
        super().__init__()
        self.model = Backbone()
        self.lm_head = nn.Linear(5, 16)
        self.generation_config = SimpleNamespace(eos_token_id=9)
        self.ambiguous = ambiguous
        self.single_reruns = 0

    def generate(self, input_ids, return_dict_in_generate=False, **kwargs):
        batch = len(input_ids)
        answers = torch.tensor([[3, 9]] * batch)
        sequences = torch.cat([input_ids, answers], dim=1)
        if not return_dict_in_generate:
            self.single_reruns += 1
            return sequences
        first = torch.zeros(batch, 16)
        first[:, 3] = 1
        first[:, 4] = 0.98 if self.ambiguous else 0
        second = torch.zeros(batch, 16)
        second[:, 9] = 1
        return SimpleNamespace(sequences=sequences, scores=[first, second])


def example(index, *, length=5, supervised=1):
    ids = torch.tensor([[1] * (length - supervised) + [3] * supervised])
    labels = ids.clone()
    labels[:, :-supervised] = -100
    full = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "labels": labels,
        "mm_token_type_ids": torch.tensor([[0, 1] + [0] * (length - 2)]),
        "pixel_values": torch.full((index + 2, 3), float(index)),
        "image_grid_thw": torch.tensor([[1, 2, index + 2]]),
    }
    prompt = {
        k: v[:, :-supervised] if k in {"input_ids", "attention_mask", "mm_token_type_ids"} else v
        for k, v in full.items()
        if k != "labels"
    }
    return {"id": str(index), "full": full, "prompt": prompt}


def test_padding_retains_supervision_and_image_boundaries():
    items = [example(0, length=5), example(1, length=7, supervised=3)]
    batch = collate_visual(items, kind="full", pad_token_id=0)
    assert batch["input_ids"].shape == (2, 7)
    assert batch["attention_mask"].tolist()[0] == [0, 0, 1, 1, 1, 1, 1]
    assert torch.equal(batch["labels"][0, 2:], items[0]["full"]["labels"][0])
    assert batch["labels"][0, :2].eq(-100).all()
    assert torch.equal(batch["pixel_values"][:2], items[0]["full"]["pixel_values"])
    assert torch.equal(batch["pixel_values"][2:], items[1]["full"]["pixel_values"])
    assert torch.equal(batch["image_grid_thw"], torch.tensor([[1, 2, 2], [1, 2, 3]]))
    prompt = collate_visual(items, kind="prompt", pad_token_id=0)
    assert "labels" not in prompt


def test_question_weighting_matches_single_example_losses_and_gradients():
    torch.manual_seed(12)
    model = ToyModel()
    items = [example(0, length=5), example(1, length=7, supervised=3)]
    reference = torch.stack([answer_token_loss(model, item["full"]) for item in items])
    reference.mean().backward()
    gradients = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    actual = question_losses(model, collate_visual(items, kind="full", pad_token_id=0))
    actual.mean().backward()
    torch.testing.assert_close(actual, reference)
    for expected, parameter in zip(gradients, model.parameters(), strict=True):
        torch.testing.assert_close(parameter.grad, expected)


@pytest.mark.parametrize(
    "field,value", [("unknown", torch.tensor(1)), ("image_grid_thw", torch.tensor([[2, 2, 2]]))]
)
def test_unsupported_inputs_fail_closed(field, value):
    item = example(0)
    item["full"][field] = value
    with pytest.raises(ValueError):
        collate_visual([item], kind="full", pad_token_id=0)


def test_missing_answer_fails():
    model = ToyModel()
    batch = example(0)["full"]
    batch["labels"].fill_(-100)
    with pytest.raises(ValueError):
        question_losses(model, batch)


def test_generation_collator_rejects_answer_labels():
    item = example(0)
    item["prompt"]["labels"] = item["full"]["labels"]
    with pytest.raises(ValueError, match="answer labels"):
        collate_visual([item], kind="prompt", pad_token_id=0)


class Dataset:
    def __init__(self, items):
        self.items = items
        self.records = [
            {"id": item["id"], "image_id": item["id"], "answer": "3", "types": {}} for item in items
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


@pytest.mark.parametrize("ambiguous", [False, True])
def test_evaluation_coverage_partial_batch_greedy_fallback_and_mode(ambiguous):
    model = ToyModel(ambiguous=ambiguous).train()
    processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0, decode=lambda ids, **kwargs: "3"))
    data = Dataset([example(0), example(1, length=6), example(2, length=7)])
    config = {"num_workers": 0, "seed": 42, "max_new_tokens": 4}
    metrics, predictions = evaluate_batched(model, processor, data, config, torch.device("cpu"), batch_size=2)
    assert model.training
    assert metrics["accuracy"] == 1
    assert metrics["questions"] == 3
    assert [p["questionId"] for p in predictions] == ["0", "1", "2"]
    assert all(p["generated_tokens"] == 2 for p in predictions)
    assert metrics["execution"]["single_example_greedy_fallbacks"] == (3 if ambiguous else 0)


def test_evaluation_restores_mode_on_failure():
    model = ToyModel().train()
    data = Dataset([example(0)])
    data.items[0]["full"]["labels"].fill_(-100)
    processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0))
    config = {"num_workers": 0, "seed": 42, "max_new_tokens": 4}
    with pytest.raises(ValueError):
        evaluate_batched(model, processor, data, config, torch.device("cpu"), batch_size=2)
    assert model.training
