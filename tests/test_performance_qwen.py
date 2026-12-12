"""Real Qwen multimodal padding/position and cross-image isolation on CPU.

Small random models supplement, rather than replace, the pinned 2B GPU canary.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from performance_runtime import collate_visual, evaluate_batched, question_losses

from looped_vision.evaluation import evaluate
from looped_vision.qwen35 import LoopSpec, installed_loop
from looped_vision.training import answer_token_loss


def tiny_model():
    torch.manual_seed(92)
    config = Qwen3_5Config(
        text_config={
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "vocab_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "layer_types": ["full_attention", "linear_attention"],
            "max_position_embeddings": 128,
            "bos_token_id": 0,
            "eos_token_id": 1,
            "pad_token_id": 2,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000,
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": True,
            },
            "linear_conv_kernel_dim": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 8,
        },
        vision_config={
            "depth": 3,
            "hidden_size": 32,
            "intermediate_size": 48,
            "out_hidden_size": 32,
            "num_heads": 4,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 1,
            "num_position_embeddings": 16,
            "in_chans": 3,
        },
        image_token_id=3,
        video_token_id=4,
        vision_start_token_id=5,
        vision_end_token_id=6,
        tie_word_embeddings=True,
    )
    config._attn_implementation = "sdpa"
    return Qwen3_5ForConditionalGeneration(config).requires_grad_(False).eval()


def inputs(index, width, answer):
    patches = 2 * width
    prompt_ids = [8, 5] + [3] * patches + [6, 10] + [11] * (index + 1)
    ids = torch.tensor([prompt_ids + answer])
    labels = torch.full_like(ids, -100)
    labels[:, -len(answer) :] = torch.tensor(answer)
    full = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "labels": labels,
        "mm_token_type_ids": ids.eq(3).long(),
        "pixel_values": torch.randn(patches, 24, generator=torch.Generator().manual_seed(index)),
        "image_grid_thw": torch.tensor([[1, 2, width]]),
    }
    prompt = {
        k: v[:, : len(prompt_ids)] if k in {"input_ids", "attention_mask", "mm_token_type_ids"} else v
        for k, v in full.items()
        if k != "labels"
    }
    return {"id": str(index), "full": full, "prompt": prompt}


class Dataset:
    def __init__(self):
        self.items = [inputs(0, 2, [12, 1]), inputs(1, 3, [12, 13, 1])]
        self.records = [{"id": i["id"], "image_id": i["id"], "answer": "12", "types": {}} for i in self.items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


@pytest.mark.parametrize("method,loops", [("original", 1), ("naive", 3), ("lstm", 3)])
def test_native_multimodal_batch_matches_single_question_losses_gradients_and_decode(method, loops):
    model = tiny_model()
    data = Dataset()
    with installed_loop(model, LoopSpec(method, loops, 1, 2, gate_width=8)) as wrapper:
        weight = wrapper.original.blocks[1].attn.qkv.weight
        weight.requires_grad_(True)
        expected = torch.stack([answer_token_loss(model, item["full"]) for item in data.items])
        expected.mean().backward()
        grad = weight.grad.clone()
        model.zero_grad(set_to_none=True)
        actual = question_losses(model, collate_visual(data.items, kind="full", pad_token_id=2))
        actual.mean().backward()
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(weight.grad, grad, atol=2e-6, rtol=2e-4)
        model.zero_grad(set_to_none=True)
        processor = SimpleNamespace(
            tokenizer=SimpleNamespace(
                pad_token_id=2,
                eos_token_id=1,
                decode=lambda ids, **kwargs: " ".join(str(i) for i in ids if i not in {0, 1, 2, 3, 4, 5, 6}),
            )
        )
        config = {"num_workers": 0, "seed": 42, "max_new_tokens": 4}
        metrics, predictions = evaluate(model, processor, data, config, torch.device("cpu"))
        batched, generated = evaluate_batched(
            model, processor, data, config, torch.device("cpu"), batch_size=2
        )
        assert [p["prediction"] for p in predictions] == [p["prediction"] for p in generated]
        assert batched["answer_nll"] == pytest.approx(metrics["answer_nll"], abs=2e-6)
        # A batched generation cache/rope delta must not contaminate the next
        # single-example training forward after periodic development evaluation.
        model.train()
        resumed_loss = answer_token_loss(model, data.items[0]["full"])
        torch.testing.assert_close(resumed_loss, expected[0], atol=2e-6, rtol=2e-5)
