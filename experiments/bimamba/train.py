"""Train two matched candidate acceptance heads with the original continuation schedule."""

import argparse
import copy
import json
import os
import time
from importlib.metadata import version
from pathlib import Path

import torch
from torch import nn

from experiments.feedback.data import configuration, records
from experiments.feedback.encoder import grounding_loss
from experiments.feedback.evaluate import stamp
from experiments.feedback.replay import LanguageReplay
from experiments.feedback.runtime import Questions, cuda_batch, load, loss
from experiments.feedback.train import atomic_save, rate, source_hashes
from looped_vision.gqa_data import file_hash, make_loader, object_hash
from looped_vision.model_runtime import parameter_hash, seed_all
from looped_vision.trainer import atomic_json, restore_rng, rng_state
from looped_vision.training import memory_snapshot

from .model import ARMS, CONFIG, METHODS, MLP_WIDTH, finish, new_head, propose, rms
from .prepare import PLAN

END = 24000
FIELDS = (
    "nll",
    "grounding",
    "gate",
    "gate_std",
    "gate_min",
    "gate_max",
    "proposal_rms",
    "candidate_relative",
    "accepted_relative",
    "location",
)
ROOT = Path("artifacts/bimamba")


def sources():
    return {
        "model.py": file_hash(Path(__file__).with_name("model.py")),
        "train.py": file_hash(Path(__file__)),
        "feedback": source_hashes(),
        "protocol.md": file_hash(PLAN),
    }


def settings():
    if os.getenv("TRITON_F32_DEFAULT") != "ieee" or os.getenv("MAMBA_DETERMINISTIC") != "1":
        raise ValueError("Set TRITON_F32_DEFAULT=ieee MAMBA_DETERMINISTIC=1")
    if not torch.are_deterministic_algorithms_enabled():
        raise ValueError("Expected deterministic execution")
    return {
        "triton_f32_default": "ieee",
        "mamba_deterministic": True,
        "mamba_ssm": version("mamba-ssm"),
        "triton": version("triton"),
        "einops": version("einops"),
    }


def build(engine, cfg, kind):
    seed_all(cfg["seed"])
    single = new_head(engine, kind)
    heads = nn.ModuleDict({k: copy.deepcopy(single) for k in ARMS})
    optim = {}
    for k, head in heads.items():
        decay = [p for p in head.parameters() if p.ndim >= 2 and not getattr(p, "_no_weight_decay", False)]
        other = [p for p in head.parameters() if p.ndim < 2 or getattr(p, "_no_weight_decay", False)]
        optim[k] = torch.optim.AdamW(
            [{"params": decay, "weight_decay": cfg["weight_decay"]}, {"params": other, "weight_decay": 0.0}],
            lr=cfg["lr"],
            foreach=False,
        )
    if parameter_hash(heads["direct"].state_dict()) != parameter_hash(heads["loop"].state_dict()):
        raise ValueError("Initial heads differ")
    return heads, optim


def head_info(head):
    params = head.state_dict()
    shared = {k: t for k, t in params.items() if not k.startswith("accept.scan.")}
    return {
        "head_sha256": parameter_hash(params),
        "common_sha256": parameter_hash(shared),
        "proposal_sha256": parameter_hash(head.proposal.state_dict()),
        "parameters": sum(p.numel() for p in head.parameters()),
        "mixer_parameters": sum(p.numel() for p in head.accept.scan.parameters()),
        "left_sha256": parameter_hash(head.accept.scan.left.state_dict()),
        "right_sha256": parameter_hash(head.accept.scan.right.state_dict()),
    }


def train_one(engine, heads, item, cfg, decoder=None):
    data = cuda_batch(item["full"])
    grid = item["profile"]["image_grid_thw"][0]
    seen = engine.observe(data["pixel_values"], grid)
    ids = item["question_ids"].cuda(non_blocking=True)
    target = item["target"]
    if target is not None:
        target = target.cuda(non_blocking=True)
    values = []
    for arm, head in heads.items():
        out = propose(engine, seen, ids, grid, head, arm)
        visual = finish(engine, seen, out.state())
        ce = loss(engine.model, data, visual) if decoder is None else decoder(data, visual)
        aux = grounding_loss(out.location_logits, target)
        ((ce + cfg["grounding_weight"] * aux) / cfg["batch"]).backward()
        with torch.no_grad():
            g = out.gate
            relative = out.delta.square().mean(-1, keepdim=True).sqrt() / rms(out.first)
            values.append(
                torch.stack(
                    [
                        ce.detach(),
                        aux.detach(),
                        g.mean(),
                        g.std(unbiased=False),
                        g.min(),
                        g.max(),
                        out.proposal.square().mean().sqrt(),
                        relative.mean(),
                        (relative * g).mean(),
                        out.location_logits.sigmoid().mean(),
                    ]
                )
            )
    return torch.stack(values).detach()


def update(heads, optim, lr, cfg):
    result = {}
    for arm, head in heads.items():

        def total(module):
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            if not grads:
                raise ValueError("Disconnected gate generator")
            return torch.linalg.vector_norm(torch.stack([g.norm() for g in grads]))

        left = total(head.accept.scan.left)
        right = total(head.accept.scan.right)
        readout = total(head.accept.readout)
        full = torch.nn.utils.clip_grad_norm_(
            head.parameters(), cfg["max_grad_norm"], error_if_nonfinite=True
        )
        for group in optim[arm].param_groups:
            group["lr"] = lr
        optim[arm].step()
        result[arm] = dict(
            zip(
                ("left_grad", "right_grad", "readout_grad", "grad"),
                torch.stack([left, right, readout, full]).tolist(),
                strict=True,
            )
        )
    return result


def identity(kind, cfg, rows, audit, head):
    info = head_info(head)
    original = json.loads(Path("artifacts/feedback/run/identity.json").read_text())
    if (
        original["base"] != audit
        or original["config"] != cfg
        or original["initial"] != info["proposal_sha256"]
    ):
        raise ValueError("Starting conditions differ from the feedback study")
    if info["left_sha256"] == info["right_sha256"]:
        raise ValueError("Shared direction weights")
    return {
        "kind": kind,
        "config": cfg,
        "stop": END,
        "mamba": CONFIG,
        "mlp_width": MLP_WIDTH,
        **info,
        "runtime": settings(),
        "base": dict(audit),
        "code": sources(),
        "train_prefix_sha256": object_hash([r["id"] for r in rows]),
    }


def resume_run(folder, ident, heads, optim):
    saved = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
    if ident != saved["identity"]:
        raise ValueError("Changed experiment")
    heads.load_state_dict(saved["heads"])
    for k, opt in optim.items():
        opt.load_state_dict(saved["optim"][k])
    restore_rng(saved["rng"])
    seen = saved["seen"]
    path = folder / "updates.jsonl"
    rows = path.read_text().splitlines()[: seen // ident["config"]["batch"]]
    if len(rows) * ident["config"]["batch"] != seen or any(
        json.loads(r)["step"] != i + 1 for i, r in enumerate(rows)
    ):
        raise ValueError("Incomplete optimizer history")
    tmp = folder / "updates.partial"
    tmp.write_text("".join(r + "\n" for r in rows))
    os.replace(tmp, path)
    return seen


def train(args):
    cfg = configuration()
    end = args.until
    batch = cfg["batch"]
    if end % batch or end <= 0 or end > END:
        raise ValueError("Stop at a batch boundary within the fixed training budget")
    folder = args.output or ROOT / args.kind
    if not args.resume and folder.exists() and any(folder.iterdir()):
        raise FileExistsError("Choose a fresh run directory")
    folder.mkdir(parents=True, exist_ok=True)
    rows = records(cfg, "train")[:END]
    with load(cfg, train=True) as (engine, proc, base, audit):
        ds = Questions(rows, proc, base, train=True)
        decoder = LanguageReplay(engine.model, args.replay, batch, budget_gib=args.budget)
        heads, optim = build(engine, cfg, args.kind)
        ident = identity(args.kind, cfg, rows, audit, heads["direct"])
        if args.resume:
            start = resume_run(folder, ident, heads, optim)
        else:
            atomic_json(folder / "identity.json", ident)
            start = 0
        if start >= end:
            raise ValueError("No additional questions")
        stamp("begin", args.kind, "from", start, "to", end, "parameters per head", ident["parameters"])
        loader = make_loader(ds, {**base, "num_workers": 2}, start=start, shuffle=False)
        now = time.monotonic()
        values = []
        with (folder / "updates.jsonl").open("a", buffering=1) as f:
            for i, item in enumerate(loader, start):
                if rows[i]["id"] != item["id"]:
                    raise ValueError("Question order changed")
                if i % batch == 0:
                    for opt in optim.values():
                        opt.zero_grad(set_to_none=True)
                values.append(train_one(engine, heads, item, cfg, decoder))
                seen = i + 1
                if seen % batch:
                    continue
                step = seen // batch
                lr = rate(cfg, step)
                stats = torch.stack(values).mean(0)
                values.clear()
                if not torch.isfinite(stats).all():
                    raise FloatingPointError("Invalid gate, loss or update")
                norms = update(heads, optim, lr, cfg)
                row = {"step": step, "seen": seen, "lr": lr}
                for j, k in enumerate(ARMS):
                    row[k] = {**dict(zip(FIELDS, stats[j].tolist(), strict=True)), **norms[k]}
                torch.cuda.synchronize()
                row.update(seconds=time.monotonic() - now, peak_gib=torch.cuda.max_memory_reserved() / 2**30)
                f.write(json.dumps(row, allow_nan=False) + "\n")
                if step <= 5 or step % 25 == 0 or seen == end:
                    stamp(
                        args.kind,
                        seen,
                        "seconds",
                        round(row["seconds"], 2),
                        "reserved GiB",
                        round(row["peak_gib"], 2),
                        "NLL",
                        *[round(row[k]["nll"], 5) for k in ARMS],
                        "gates",
                        *[round(row[k]["gate"], 4) for k in ARMS],
                    )
                if step % cfg["save_every"] == 0 or seen == end:
                    os.fsync(f.fileno())
                    payload = {"seen": seen, "identity": ident, "heads": heads.state_dict()}
                    atomic_save(
                        folder / "latest.pt",
                        {
                            **payload,
                            "optim": {k: o.state_dict() for k, o in optim.items()},
                            "rng": rng_state(),
                        },
                    )
                    if seen == END:
                        atomic_save(folder / "heads.pt", payload)
                if seen == end:
                    break
                now = time.monotonic()
        if seen != end:
            raise ValueError("Incorrect sample budget")
        audit.update(
            start=start,
            seen=seen,
            memory=memory_snapshot(torch.device("cuda")),
            replay=decoder.stats(),
            final={k: head_info(heads[k]) for k in ARMS},
        )
    atomic_json(folder / f"session_{start:06d}_{end:06d}.json", audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=METHODS)
    p.add_argument("--until", type=int, default=END)
    p.add_argument("--output", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--budget", type=float, default=13.25)
    p.add_argument("--replay", type=int, nargs="*", default=[])
    train(p.parse_args())
