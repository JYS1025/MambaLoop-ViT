"""Fit a paired K=1 exit correction and K=2 feedback on one frozen SFT checkpoint."""

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import torch
from torch import nn

from looped_vision.gqa_data import file_hash, make_loader, object_hash
from looped_vision.model_runtime import parameter_hash, seed_all
from looped_vision.trainer import atomic_json, restore_rng, rng_state
from looped_vision.training import memory_snapshot

from .data import DEFAULT, configuration, records
from .encoder import grounding_loss
from .replay import LanguageReplay
from .runtime import Questions, cuda_batch, load, loss

ARMS = ("direct", "loop")


def rate(cfg, step):
    """1-indexed, independent of intermediate stopping or resume."""
    total = cfg["examples"] // cfg["batch"]
    warm = cfg["warmup"]
    if not 1 <= step <= total:
        raise ValueError("Invalid step")
    if step <= warm:
        return cfg["lr"] * step / warm
    t = (step - warm) / (total - warm)
    floor = cfg["min_lr_ratio"]
    return cfg["lr"] * (floor + (1 - floor) * 0.5 * (1 + math.cos(t * math.pi)))


def source_hashes():
    return {
        k: file_hash(Path(__file__).with_name(k))
        for k in ("data.py", "encoder.py", "runtime.py", "train.py", "replay.py")
    }


def atomic_save(path, data):
    temp = path.with_suffix(".pt.tmp")
    torch.save(data, temp)
    os.replace(temp, path)


def build(engine, cfg):
    seed_all(cfg["seed"])
    head = engine.new_head(cfg)
    arms = nn.ModuleDict({k: copy.deepcopy(head) for k in ARMS})
    if parameter_hash(arms["direct"].state_dict()) != parameter_hash(arms["loop"].state_dict()):
        raise AssertionError("Unequal initial conditions")
    optim = {}
    for key, mod in arms.items():
        decay = [p for p in mod.parameters() if p.ndim >= 2]
        plain = [p for p in mod.parameters() if p.ndim < 2]
        optim[key] = torch.optim.AdamW(
            [{"params": decay, "weight_decay": cfg["weight_decay"]}, {"params": plain, "weight_decay": 0.0}],
            lr=cfg["lr"],
            foreach=False,
        )
    return arms, optim


def train_one(engine, arms, item, cfg, decoder=None):
    full = cuda_batch(item["full"])
    q = item["question_ids"].cuda(non_blocking=True)
    target = item["target"]
    if target is not None:
        target = target.cuda(non_blocking=True)
    # The no-grad portion is identical in both conditions, so compute it only once.
    x = engine.observe(full["pixel_values"], item["profile"]["image_grid_thw"][0])
    values = []
    for key, head in arms.items():
        merged, logits, delta = engine.merge(x, q, head, key)
        nll = loss(engine.model, full, merged) if decoder is None else decoder(full, merged)
        aux = grounding_loss(logits, target)
        objective = nll + cfg["grounding_weight"] * aux
        (objective / cfg["batch"]).backward()
        with torch.no_grad():
            gates = logits.sigmoid()
            values.append(
                torch.stack(
                    [
                        nll.detach(),
                        aux.detach(),
                        gates.mean(),
                        gates.std(unbiased=False),
                        delta.square().mean().sqrt(),
                        delta.square().mean(-1).sqrt().amax(),
                    ]
                )
            )
    return torch.stack(values).detach()


def run(cfg, output, until, resume, replay=()):
    data = records(cfg, "train")[: cfg["examples"]]
    batch = cfg["batch"]
    if not 0 < until <= len(data) or until % batch:
        raise ValueError("Stop at a positive batch boundary within the planned schedule")
    latest = output / "latest.pt"
    log = output / "updates.jsonl"
    if not resume and output.exists() and any(output.iterdir()):
        raise FileExistsError("Use --resume or choose a new output directory")
    output.mkdir(exist_ok=True, parents=True)
    with load(cfg, train=True) as (engine, proc, base, audit):
        decoder = LanguageReplay(engine.model, replay, batch)
        dataset = Questions(data, proc, base, train=True)
        arms, optim = build(engine, cfg)
        ident = {
            "schema": 1,
            "config": cfg,
            "train_ids": object_hash([r["id"] for r in data]),
            "code": source_hashes(),
            "base": dict(audit),
            "initial": parameter_hash(arms["direct"].state_dict()),
            "parameters_per_arm": sum(p.numel() for p in arms["loop"].parameters()),
        }
        start = 0
        if resume:
            ck = torch.load(latest, map_location="cpu", weights_only=True)
            if ck["identity"] != ident:
                raise ValueError("Cannot resume a changed experiment")
            arms.load_state_dict(ck["heads"])
            start = ck["seen"]
            for k in ARMS:
                optim[k].load_state_dict(ck["optim"][k])
            restore_rng(ck["rng"])
            lines = log.read_text().splitlines()[: start // batch]
            if len(lines) != start // batch or any(
                json.loads(line)["step"] != j + 1 for j, line in enumerate(lines)
            ):
                raise ValueError("Missing log records before the saved cursor")
            tmp = output / "updates.jsonl.tmp"
            tmp.write_text("".join(s + "\n" for s in lines))
            os.replace(tmp, log)
        else:
            atomic_json(output / "identity.json", ident)
        if start >= until:
            raise ValueError(f"Already trained to {start} examples")
        loader = make_loader(dataset, {**base, "num_workers": 2}, start=start, shuffle=False)
        updates = start // batch
        last = time.monotonic()
        buffer = []
        print("training", start, until, "parameters per arm", ident["parameters_per_arm"], flush=True)
        with log.open("a", buffering=1) as f:
            for i, item in enumerate(loader, start):
                if item["id"] != data[i]["id"]:
                    raise AssertionError("Training order mismatch")
                if i % batch == 0:
                    for opt in optim.values():
                        opt.zero_grad(set_to_none=True)
                buffer.append(train_one(engine, arms, item, cfg, decoder))
                seen = i + 1
                if seen % batch:
                    continue
                step = seen // batch
                lr = rate(cfg, step)
                stats = torch.stack(buffer).mean(0)
                if not torch.isfinite(stats).all():
                    raise FloatingPointError("Non-finite loss, gate or update")
                row = {"step": step, "seen": seen, "lr": lr}
                for j, k in enumerate(ARMS):
                    grad = torch.nn.utils.clip_grad_norm_(
                        arms[k].parameters(), cfg["max_grad_norm"], error_if_nonfinite=True
                    )
                    for group in optim[k].param_groups:
                        group["lr"] = lr
                    optim[k].step()
                    row[k] = dict(
                        zip(
                            ("nll", "grounding", "gate", "gate_std", "delta_rms", "mean_peak_delta"),
                            stats[j].tolist(),
                            strict=True,
                        )
                    )
                    row[k]["grad"] = float(grad)
                buffer.clear()
                if step == updates + 1 and any(p.grad is not None for p in engine.model.parameters()):
                    raise RuntimeError("Unexpected gradient on the pretrained model")
                torch.cuda.synchronize()
                now = time.monotonic()
                row["seconds"] = now - last
                row["peak_gib"] = torch.cuda.max_memory_reserved() / 2**30
                f.write(json.dumps(row, allow_nan=False) + "\n")
                if step <= updates + 3 or step % 25 == 0 or seen == until:
                    print(
                        time.strftime("%H:%M:%S"),
                        "trained",
                        seen,
                        "step",
                        step,
                        "sec",
                        round(row["seconds"], 2),
                        "GiB",
                        round(row["peak_gib"], 2),
                        "nll",
                        *(round(row[k]["nll"], 5) for k in ARMS),
                        flush=True,
                    )
                if step % cfg["save_every"] == 0 or seen in cfg["milestones"] or seen == until:
                    os.fsync(f.fileno())
                    payload = {"identity": ident, "heads": arms.state_dict(), "seen": seen}
                    atomic_save(
                        latest,
                        {
                            **payload,
                            "optim": {k: o.state_dict() for k, o in optim.items()},
                            "rng": rng_state(),
                        },
                    )
                    if seen in cfg["milestones"] or seen == until:
                        atomic_save(output / f"heads_{seen:06d}.pt", payload)
                if seen == until:
                    break
                last = time.monotonic()
        if seen != until:
            raise RuntimeError("Unexpected end of training manifest")
        audit.update(
            start=start, seen=seen, memory=memory_snapshot(torch.device("cuda")), replay=decoder.stats()
        )
    atomic_json(output / f"session_{start:06d}_{until:06d}.json", audit)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--config", type=Path, default=DEFAULT)
    arg.add_argument("--output", type=Path, default=Path("artifacts/feedback/run"))
    arg.add_argument("--until", type=int)
    arg.add_argument("--resume", action="store_true")
    arg.add_argument(
        "--replay",
        type=int,
        nargs="*",
        default=[],
        help="Exact, unpadded decoder lengths to capture when memory allows",
    )
    args = arg.parse_args()
    config = configuration(args.config)
    run(
        config,
        args.output,
        config["examples"] if args.until is None else args.until,
        args.resume,
        args.replay,
    )
