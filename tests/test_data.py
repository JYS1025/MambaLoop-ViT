import pytest
import torch

from looped_vision.data import answer_labels, assert_disjoint, make_synthetic_dataset


def test_answer_mask_ignores_prompt_eos_and_trailing_template_tokens():
    ids = torch.tensor([[1, 99, 3, 5, 99, 7]])
    assert answer_labels(ids, 3, 99).tolist() == [[-100, -100, -100, 5, 99, -100]]
    assert ids.tolist() == [[1, 99, 3, 5, 99, 7]]


def test_missing_answer_terminator_fails():
    with pytest.raises(ValueError, match="terminator"):
        answer_labels(torch.tensor([[1, 99, 3, 5]]), 3, 99)


def test_split_content_leak_is_rejected(tmp_path):
    train, val = make_synthetic_dataset(tmp_path, resolution=64)
    assert_disjoint(train, val)
    val[0]["image"] = train[0]["image"]
    with pytest.raises(ValueError, match="image-content"):
        assert_disjoint(train, val)
