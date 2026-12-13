"""Answer a question about one local image without loading any question manifest or annotations."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import torch

from .controls import EXTRA, attach, originals
from .controls import packed as packed_controls
from .data import DEFAULT, configuration
from .evaluate import heads_for, selection, tag
from .inference import generate, inputs
from .portable import DEFAULT_MODEL, open_bundle
from .runtime import cuda_batch, load


@contextmanager
def selected_model(cfg, args, arms):
    controls = any(name in EXTRA for name in arms)
    if args.bundle:
        with open_bundle(args.bundle, args.model_path) as (engine, proc, base, heads):
            if controls:
                meta = json.loads((args.bundle / "config.json").read_text())
                heads.update(attach(engine, meta["feedback"], arms, packed_controls(args.bundle)))
            yield engine, proc, base, heads
        return
    step = selection(args.selection, cfg, args.run) if arms != ["base"] else None
    with load(cfg) as (engine, processor, base, _audit):
        chosen = {} if step is None else heads_for(engine, cfg, args.run, [step])[0]
        heads = {arm: chosen[tag(step, arm)] for arm in arms if arm in ("direct", "loop")}
        if controls:
            if cfg != configuration():
                raise ValueError("Control suite requires the registered primary configuration")
            heads.update(attach(engine, cfg, arms, originals(args.run.parent)[0]))
        yield engine, processor, base, heads


def predict(cfg, args):
    arms = ["base", "direct", "loop"] if args.arm == "all" else [args.arm]
    if args.arm == "suite":
        arms = ["base", "direct", "loop", *EXTRA]
    with selected_model(cfg, args, arms) as (engine, processor, base, heads), torch.inference_mode():
        prompt, words = inputs(processor, base, args.image, args.question)
        batch = cuda_batch(prompt)
        answers = {}
        for arm in arms:
            tokens = generate(
                engine, heads.get(arm), arm.removesuffix("43"), words.cuda(), batch, base["max_new_tokens"]
            )
            answers[arm] = processor.tokenizer.decode(tokens, skip_special_tokens=True).strip()
    return answers


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("question")
    p.add_argument("--arm", choices=["base", "direct", "loop", "all", *EXTRA, "suite"], default="loop")
    p.add_argument(
        "--bundle", type=Path, help="Portable adapter directory. Does not require local training runs."
    )
    p.add_argument("--model-path", type=Path, default=DEFAULT_MODEL, help="Backbone path for --bundle")
    p.add_argument("--config", type=Path, default=DEFAULT)
    p.add_argument("--run", type=Path, default=Path("artifacts/feedback/run"))
    p.add_argument("--selection", type=Path, default=Path("artifacts/feedback/dev/summary.json"))
    args = p.parse_args()
    print(json.dumps(predict(configuration(args.config), args), ensure_ascii=False))
