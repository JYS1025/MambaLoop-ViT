"""Plug the feedback head into Qwen for standard, single-image greedy generation."""

from contextlib import contextmanager

import torch
from PIL import Image
from torch import nn
from transformers.modeling_outputs import BaseModelOutputWithPooling

from .encoder import apply_feedback


def inputs(processor, base, path, question):
    if not question.strip():
        raise ValueError("Expected a question")
    with Image.open(path) as source:
        image = source.convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question + base["prompt_suffix"]},
            ],
        }
    ]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    batch = processor(
        text=[prompt],
        images=[image],
        return_tensors="pt",
        size={"shortest_edge": 32 * 32, "longest_edge": base["image_resolution"] ** 2},
    )
    ids = processor.tokenizer(question, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    n = int(batch["input_ids"].ne(processor.image_token_id).sum())
    if not len(ids) or n > base["max_nonimage_tokens"] or batch["image_grid_thw"].shape != (1, 3):
        raise ValueError("Expected one image and a question within the training prompt budget")
    return dict(batch), ids


class ConditionedVision(nn.Module):
    def __init__(self, engine, head, arm, question_ids):
        super().__init__()
        self.engine = engine
        self.head = head
        self.arm = arm
        self.question_ids = question_ids
        self.config = engine.vision.config
        self.spatial_merge_size = engine.vision.spatial_merge_size
        self.dtype = engine.vision.dtype
        self.device = engine.vision.device

    def forward(self, hidden_states, grid_thw, return_dict=True, **kwargs):
        if grid_thw.shape != (1, 3) or self.question_ids.ndim != 1:
            raise ValueError("Feedback requires a single still image and a single question")
        if kwargs.get("output_hidden_states") or kwargs.get("output_attentions"):
            raise NotImplementedError("Intermediate layer capture is unavailable")
        engine = self.engine
        grid = tuple(grid_thw[0].tolist())
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            if self.arm == "entry":
                from .entry import Entry

                control = Entry(engine)
                x = control.observe(hidden_states, grid)
                last, _, _ = control.hidden(x, self.question_ids, self.head)
            else:
                x = engine.observe(hidden_states, grid)
                question = engine.model.model.get_input_embeddings()(self.question_ids).float()
                update, _ = self.head(x.entry, x.first, question)
                last = apply_feedback(
                    engine.vision.blocks, x.entry, x.first, x.metadata, engine.window, update, self.arm
                )
            output = BaseModelOutputWithPooling(
                last_hidden_state=last, pooler_output=engine.vision.merger(last)
            )
        return output if return_dict else output.to_tuple()


@contextmanager
def conditioned(engine, head, arm, question_ids):
    """Scope one question to one model call. Always restore the original vision object."""
    model = engine.model
    original = model.model.visual
    if arm not in ("base", "direct", "loop", "entry"):
        raise ValueError(arm)
    try:
        if arm != "base":
            model.model.visual = ConditionedVision(engine, head, arm, question_ids).eval()
        yield model
    finally:
        model.model.visual = original


@torch.inference_mode()
def generate(engine, head, arm, question_ids, prompt, cap=32):
    if "labels" in prompt:
        raise ValueError("Do not pass teacher-forcing inputs to generation")
    with conditioned(engine, head, arm, question_ids) as model, torch.autocast("cuda", dtype=torch.bfloat16):
        result = model.generate(**prompt, do_sample=False, max_new_tokens=cap, use_cache=True)
    return result[0, prompt["input_ids"].shape[1] :].tolist()
