"""One-pass input correction with symmetric earlier features for a placement control."""

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from looped_vision.gqa_data import file_hash, make_loader, object_hash
from looped_vision.model_runtime import parameter_hash
from looped_vision.trainer import atomic_json, restore_rng, rng_state
from looped_vision.training import memory_snapshot

from .data import DEFAULT, configuration, records
from .encoder import run_blocks
from .evaluate import selection, stamp
from .replay import LanguageReplay
from .runtime import Questions, load
from .train import atomic_save, build, rate, source_hashes, train_one

PLAN = Path(__file__).with_name("entry_plan.md")
STEPS = 24000


@dataclass
class Prefix:
    entry: torch.Tensor
    earlier: torch.Tensor
    metadata: dict


class Entry:
    """The new head sees features eight blocks earlier instead of eight blocks later."""

    def __init__(self, engine):
        self.engine = engine
        self.model = engine.model
        self.tower = engine.vision
        self.start = engine.window.start
        self.split = 2 * self.start - engine.window.stop
        if self.split <= 0 or not self.split < self.start < engine.window.stop <= len(self.tower.blocks):
            raise ValueError("Need an earlier set of features at equal depth distance")

    @torch.no_grad()
    def observe(self, pixels, grid):
        with torch.autocast(device_type=pixels.device.type, enabled=False):
            pos, meta = self.engine._layout(tuple(grid))
            x = self.tower.patch_embed(pixels.float()) + pos
            prev = run_blocks(self.tower.blocks, x, meta, 0, self.split)
            entry = run_blocks(self.tower.blocks, prev, meta, self.split, self.start)
            return Prefix(entry, prev, meta)

    def hidden(self, seen, question_ids, head):
        x = seen.entry
        with torch.autocast(device_type=x.device.type, enabled=False):
            words = self.model.model.get_input_embeddings()(question_ids).float()
            delta, logits = head(x, seen.earlier, words)
            h = x + x.square().mean(-1, keepdim=True).sqrt() * delta
            h = run_blocks(self.tower.blocks, h, seen.metadata, self.start, len(self.tower.blocks))
            return h, logits, delta

    def merge(self, seen, question_ids, head, arm="entry"):
        if arm != "entry":
            raise ValueError("One-pass input correction only")
        h, logits, delta = self.hidden(seen, question_ids, head)
        with torch.autocast(device_type=h.device.type, enabled=False):
            merged = self.tower.merger(h)
            if merged.dtype != torch.float32:
                raise ValueError("Unexpected visual precision")
            return merged, logits, delta


def identity(cfg, data, root, audit, head):
    original = json.loads((root / "run/identity.json").read_text())
    linked = selection(root / "dev/summary.json", cfg, root / "run", require_all=True)
    ident = {
        "schema": 1,
        "config": cfg,
        "train_ids": object_hash([r["id"] for r in data]),
        "base": dict(audit),
        "initial": parameter_hash(head.state_dict()),
        "parameters_per_arm": sum(p.numel() for p in head.parameters()),
        "code": source_hashes(),
    }
    if ident != original or linked != STEPS:
        raise ValueError("The conditions do not match the comparison")
    return {
        **ident,
        "until": linked,
        "plan_sha256": file_hash(PLAN),
        "entry_sha256": file_hash(Path(__file__)),
    }


def train(cfg, args):
    data = records(cfg, "train")[: cfg["examples"]]
    batch = cfg["batch"]
    folder = args.output
    if not args.resume and folder.exists() and any(folder.iterdir()):
        raise FileExistsError("Use a new directory or resume")
    folder.mkdir(exist_ok=True, parents=True)
    log = folder / "updates.jsonl"
    checkpoint = folder / "latest.pt"
    with load(cfg, train=True) as (engine, proc, base, audit):
        controller = Entry(engine)
        decoder = LanguageReplay(engine.model, args.replay, batch)
        modules, opts = build(engine, cfg)
        head, optim = modules["loop"], opts["loop"]
        del modules, opts
        ident = identity(cfg, data, args.root, audit, head)
        start = 0
        if args.resume:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved["identity"] != ident:
                raise ValueError("Cannot change the comparison on resume")
            head.load_state_dict(saved["head"])
            optim.load_state_dict(saved["optim"])
            start = saved["seen"]
            restore_rng(saved["rng"])
            lines = log.read_text().splitlines()[: start // batch]
            if len(lines) * batch != start or any(
                json.loads(line)["step"] != j + 1 for j, line in enumerate(lines)
            ):
                raise ValueError("Missing optimizer updates")
            tmp = log.with_suffix(".tmp")
            tmp.write_text("".join(line + "\n" for line in lines))
            os.replace(tmp, log)
        else:
            atomic_json(folder / "identity.json", ident)
        if start >= STEPS:
            raise ValueError("Already complete")
        dataset = Questions(data[:STEPS], proc, base, train=True)
        loader = make_loader(dataset, {**base, "num_workers": 2}, start=start, shuffle=False)
        samples = []
        now = time.monotonic()
        with log.open("a", buffering=1) as stream:
            for index, item in enumerate(loader, start):
                if item["id"] != data[index]["id"]:
                    raise ValueError("Changed sample order")
                if index % batch == 0:
                    optim.zero_grad(set_to_none=True)
                measures = train_one(controller, {"entry": head}, item, cfg, decoder)
                samples.append(measures[0])
                seen = index + 1
                if seen % batch:
                    continue
                step = seen // batch
                lr = rate(cfg, step)
                stats = torch.stack(samples).mean(0)
                samples.clear()
                if not torch.isfinite(stats).all():
                    raise FloatingPointError("Non-finite update")
                grad = torch.nn.utils.clip_grad_norm_(
                    head.parameters(), cfg["max_grad_norm"], error_if_nonfinite=True
                )
                for group in optim.param_groups:
                    group["lr"] = lr
                optim.step()
                metrics = dict(
                    zip(
                        ("nll", "grounding", "gate", "gate_std", "delta_rms", "mean_peak_delta"),
                        stats.tolist(),
                        strict=True,
                    )
                )
                metrics["grad"] = float(grad)
                torch.cuda.synchronize()
                row = {
                    "step": step,
                    "seen": seen,
                    "lr": lr,
                    "entry": metrics,
                    "seconds": time.monotonic() - now,
                    "peak_gib": torch.cuda.max_memory_reserved() / 2**30,
                }
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                if step <= 3 or step % 25 == 0:
                    stamp("entry", seen, "NLL", round(metrics["nll"], 5), "seconds", round(row["seconds"], 2))
                if step % cfg["save_every"] == 0 or seen == STEPS:
                    os.fsync(stream.fileno())
                    atomic_save(
                        checkpoint,
                        {
                            "identity": ident,
                            "head": head.state_dict(),
                            "optim": optim.state_dict(),
                            "seen": seen,
                            "rng": rng_state(),
                        },
                    )
                if seen == STEPS:
                    break
                now = time.monotonic()
        if seen != STEPS:
            raise ValueError("Incomplete control")
        audit.update(
            start=start, seen=seen, memory=memory_snapshot(torch.device("cuda")), replay=decoder.stats()
        )
    atomic_json(folder / f"session_{start:06d}_{seen:06d}.json", audit)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--config", type=Path, default=DEFAULT)
    arg.add_argument("--root", type=Path, default=Path("artifacts/feedback"))
    arg.add_argument("--output", type=Path, default=Path("artifacts/feedback/entry/run"))
    arg.add_argument("--resume", action="store_true")
    arg.add_argument("--replay", type=int, nargs="*", default=[])
    options = arg.parse_args()
    train(configuration(options.config), options)
