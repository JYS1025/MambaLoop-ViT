"""Single-image generation without boxes, training data or any answer tokens."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers.modeling_outputs import BaseModelOutputWithPooling

from experiments.feedback.encoder import run_blocks
from experiments.feedback.inference import ConditionedVision, inputs
from experiments.feedback.inference import generate as simple_generate
from experiments.feedback.portable import DEFAULT_MODEL, open_bundle
from experiments.feedback.runtime import cuda_batch

from .model import finish, propose
from .statistics import HEADS, NAMES


class CandidateVision(ConditionedVision):
    """Run the actual candidate in the Hugging Face visual call, with no duplicate prefix."""

    def forward(self, hidden_states, grid_thw, return_dict=True, **kwargs):
        if grid_thw.shape != (1, 3) or self.question_ids.ndim != 1 or self.arm not in HEADS:
            raise ValueError("Expected one still image and a single question")
        if kwargs.get("output_hidden_states") or kwargs.get("output_attentions"):
            raise NotImplementedError("Intermediate layer capture is unavailable")
        engine, grid = self.engine, tuple(grid_thw[0].tolist())
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            seen = engine.observe(hidden_states, grid)
            arm = self.arm.split("_")[1]
            candidate = propose(engine, seen, self.question_ids, grid, self.head, arm)
            blocks = engine.vision.blocks
            last = run_blocks(blocks, candidate.state(), seen.metadata, engine.window.stop, len(blocks))
            output = BaseModelOutputWithPooling(
                last_hidden_state=last, pooler_output=engine.vision.merger(last)
            )
        return output if return_dict else output.to_tuple()


@contextmanager
def conditioned(engine, head, arm, ids):
    visual = engine.model.model.visual
    try:
        engine.model.model.visual = CandidateVision(engine, head, arm, ids).eval()
        yield engine.model
    finally:
        engine.model.model.visual = visual


def encode(engine, head, arm, ids, grid, pixels):
    seen = engine.observe(pixels, grid)
    if arm in HEADS:
        candidate = propose(engine, seen, ids, grid, head, arm.split("_")[1])
        return finish(engine, seen, candidate.state())
    if arm not in NAMES:
        raise ValueError(arm)
    return engine.merge(seen, ids, head, arm)[0]


@torch.inference_mode()
def generate(engine, head, arm, ids, prompt, cap=32):
    if arm not in HEADS:
        return simple_generate(engine, head, arm, ids, prompt, cap)
    if "labels" in prompt:
        raise ValueError("Labels forbidden during generation")
    with conditioned(engine, head, arm, ids) as model, torch.autocast("cuda", dtype=torch.bfloat16):
        sequence = model.generate(**prompt, do_sample=False, max_new_tokens=cap, use_cache=True)
    return sequence[0, prompt["input_ids"].shape[1] :].tolist()


def predict(args):
    from .portable import attach

    names = NAMES if args.arm == "all" else (args.arm,)
    with (
        open_bundle(args.bundle, args.model_path) as (engine, processor, base, heads),
        torch.inference_mode(),
    ):
        heads.update(attach(engine, args.bundle, names))
        prompt, ids = inputs(processor, base, args.image, args.question)
        gpu, q = cuda_batch(prompt), ids.cuda()
        result = {}
        for name in names:
            tokens = generate(engine, heads.get(name), name, q, gpu, base["max_new_tokens"])
            result[name] = processor.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("question")
    p.add_argument("--arm", choices=[*NAMES, "all"], default="bimamba_loop")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    print(json.dumps(predict(p.parse_args()), ensure_ascii=False))
