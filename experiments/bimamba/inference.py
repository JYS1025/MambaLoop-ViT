"""Single-image generation without boxes, training data or any answer tokens."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch

from experiments.feedback import inference
from experiments.feedback.encoder import run_blocks
from experiments.feedback.portable import DEFAULT_MODEL, open_bundle
from experiments.feedback.runtime import cuda_batch

from .model import finish, propose
from .statistics import HEADS, NAMES


class CandidateVision(inference.ConditionedVision):
    """The proposal and acceptance gate run before the shared frozen tail."""

    arms = (*inference.ConditionedVision.arms, *HEADS)

    def hidden(self, pixels, grid):
        if self.arm not in HEADS:
            return super().hidden(pixels, grid)
        engine = self.engine
        seen = engine.observe(pixels, grid)
        state = propose(engine, seen, self.question_ids, grid, self.head, self.arm.split("_")[1]).state()
        blocks = engine.vision.blocks
        return run_blocks(blocks, state, seen.metadata, engine.window.stop, len(blocks))


conditioned = partial(inference.conditioned, vision=CandidateVision)
generate = partial(inference.generate, vision=CandidateVision)


def encode(engine, head, arm, ids, grid, pixels):
    if arm not in HEADS:
        return inference.encode(engine, head, arm, ids, grid, pixels)
    seen = engine.observe(pixels, grid)
    candidate = propose(engine, seen, ids, grid, head, arm.split("_")[1])
    return finish(engine, seen, candidate.state())


def predict(args):
    from .portable import attach

    names = NAMES if args.arm == "all" else (args.arm,)
    with (
        open_bundle(args.bundle, args.model_path) as (engine, processor, base, heads),
        torch.inference_mode(),
    ):
        heads.update(attach(engine, args.bundle, names))
        prompt, ids = inference.inputs(processor, base, args.image, args.question)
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
