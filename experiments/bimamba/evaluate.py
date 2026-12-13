"""Score the seven frozen conditions without retaining a full evaluation set of image tensors."""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from experiments.feedback.data import configuration, records
from experiments.feedback.evaluate import (
    cpu_text,
    heads_for,
    score_features,
    selection,
    stamp,
    tag,
    write_csv,
)
from experiments.feedback.runtime import Questions, load
from experiments.feedback.view_study import score_answers
from looped_vision.gqa_data import file_hash, object_hash
from looped_vision.layout import native_to_raster_indices
from looped_vision.trainer import atomic_json
from looped_vision.training import memory_snapshot

from .model import ARMS, METHODS, finish, new_head, propose, rms
from .prepare import PLAN, read_reserve
from .statistics import GATE_STATS, HEADS, INTERVENTIONS, NAMES, summarize
from .train import END, ROOT, head_info, settings, sources

STUDY = Path("artifacts/feedback")
RESERVE = "2ba2031dbf78dab3ad9c088883545e15dfd2d458968b3a93f34decb3854e815d"


def fitted(engine, root, cfg):
    checkpoint = selection(STUDY / "dev/summary.json", cfg, STUDY / "run", require_all=True)
    if checkpoint != END:
        raise ValueError("Unexpected original checkpoint")
    upstream, files = heads_for(engine, cfg, STUDY / "run", [END])
    original = {arm: upstream[tag(END, arm)] for arm in ARMS}
    choices = {}
    hashes = {"feedback": files[END]}
    inits = []
    for kind in METHODS:
        p = root / kind / "heads.pt"
        state = torch.load(p, map_location="cpu", weights_only=True)
        ident = state["identity"]
        if (
            state["seen"] != END
            or ident["config"] != cfg
            or ident["kind"] != kind
            or ident["code"] != sources()
        ):
            raise ValueError("Mismatched candidate-gating weights")
        if ident["runtime"] != settings():
            raise ValueError("Changed precision or kernel versions")
        inits.append(ident["common_sha256"])
        hashes[kind] = file_hash(p)
        for arm in ARMS:
            prefix = arm + "."
            head = new_head(engine, kind)
            head.load_state_dict(
                {k[len(prefix) :]: v for k, v in state["heads"].items() if k.startswith(prefix)}
            )
            if head_info(head)["head_sha256"] == ident["head_sha256"]:
                raise ValueError("Untrained head")
            choices[kind + "_" + arm] = head.requires_grad_(False).eval()
    if len(set(inits)) != 1 or tuple(choices) != HEADS:
        raise ValueError("Common initialization or arms differ")
    return original, choices, hashes


def alternate_gates(head, out, grid):
    fixed = torch.Generator().manual_seed(42)
    perm = torch.randperm(len(out.first), generator=fixed).to(out.first.device)
    reordered = head.accept(out.first, out.delta, out.latent, grid, shuffle=perm)
    return {
        "mean": out.gate.mean().expand_as(out.gate),
        "shuffled": reordered,
        "full": torch.ones_like(out.gate),
    }


def diagnostics(out):
    g = out.gate
    shift = out.delta.square().mean(-1, keepdim=True).sqrt() / rms(out.first)
    return torch.stack(
        [
            g.mean(),
            g.std(unbiased=False),
            shift.mean(),
            (shift * g).mean(),
            (g > 0.9).float().mean(),
            (g < 0.1).float().mean(),
        ]
    )


def maps(conditions, grid):
    _, h, w = grid
    order = native_to_raster_indices(h, w, 2)
    return {k: out.gate.detach().cpu()[order].reshape(h, w).tolist() for k, out in conditions.items()}


def encode(engine, original, heads, ds, audit, dev):
    t0 = time.monotonic()
    indices = sorted(range(len(ds)), key=lambda i: ds.records[i]["image_id"])
    previous = None
    items = {}
    checked = set()
    for j, item in enumerate(DataLoader(ds, batch_size=None, num_workers=2, sampler=indices)):
        index = indices[j]
        r = ds.records[index]
        if item["id"] != r["id"] or "labels" in item["prompt"]:
            raise ValueError("Misaligned prompt or labels in generation")
        im = r["image_id"]
        grid = tuple(item["profile"]["image_grid_thw"][0])
        if im != previous:
            previous = im
            pixels = item["prompt"]["pixel_values"].cuda()
            seen = engine.observe(pixels, grid)
            k1 = engine.merge(seen)[0]
            if grid not in checked:
                native = engine.model.model.visual(
                    pixels, grid_thw=item["prompt"]["image_grid_thw"].cuda(), return_dict=True
                )
                torch.testing.assert_close(k1, native.pooler_output, atol=0, rtol=0)
                checked.add(grid)
            baseline = k1.bfloat16().cpu()
        features = {"base": baseline}
        ids = item["question_ids"].cuda()
        for k, head in original.items():
            features[k] = engine.merge(seen, ids, head, k)[0].bfloat16().cpu()
        responses = {}
        for k, head in heads.items():
            arm = k.split("_")[1]
            out = propose(engine, seen, ids, grid, head, arm)
            responses[k] = out
            features[k] = finish(engine, seen, out.state()).bfloat16().cpu()
            if dev and arm == "loop":
                changes = alternate_gates(head, out, grid)
                if k == "mlp_loop":
                    torch.testing.assert_close(changes["shuffled"], out.gate, atol=2e-6, rtol=0)
                else:
                    for key, g in changes.items():
                        features["intervene_" + key] = finish(engine, seen, out.state(g)).bfloat16().cpu()
        values = torch.stack([diagnostics(out) for out in responses.values()]).cpu().tolist()
        details = {
            k + "_" + label: v
            for k, metrics in zip(HEADS, values, strict=True)
            for label, v in zip(GATE_STATS, metrics, strict=True)
        }
        items[index] = {
            "question_id": r["id"],
            "image_id": im,
            "features": features,
            "stats": details,
            "full": cpu_text(item["full"]),
            "prompt": cpu_text(item["prompt"]),
        }
        if dev and index < 4:
            items[index]["heat"] = {"question_id": r["id"], "image_id": im, "maps": maps(responses, grid)}
        if (j + 1) % 500 == 0:
            stamp("encoded", j + 1, "seconds", round(time.monotonic() - t0))
    audit.update(vision_seconds=time.monotonic() - t0, grid_checks=len(checked))
    return [items[i] for i in range(len(ds))]


def crosscheck(results):
    with (STUDY / "dev/answers.csv").open() as f:
        for a, b in zip(results, csv.DictReader(f), strict=True):
            if (a["question_id"], a["image_id"]) != (b["question_id"], b["image_id"]):
                raise ValueError("Different development manifest")
            for name in ("base", "direct", "loop"):
                if any(int(a[name + s]) != int(b[name + s]) for s in ("_tokens", "_correct")):
                    raise ValueError("Unchanged model answers failed to replicate")
                if abs(float(a[name + "_nll"]) - float(b[name + "_nll"])) > 2e-6:
                    raise ValueError("Historical NLL changed")


def run(args):
    cfg = configuration()
    dev = args.role == "dev"
    if args.shard_size <= 0 or args.shard_size > 2048:
        raise ValueError("Choose a shard size in 1..2048 for bounded host memory")
    if dev:
        data = records(cfg, "dev")
    else:
        data = read_reserve(args.reserve, RESERVE)
    dest = args.output or args.root / args.role
    if dest.exists() and any(dest.iterdir()) and not args.resume:
        raise FileExistsError("Use --resume only with matching completed shards")
    dest.mkdir(exist_ok=True, parents=True)
    reports = []
    scores = []
    heat = []
    with load(cfg) as (engine, proc, base, audit), torch.inference_mode():
        original, heads, hashes = fitted(engine, args.root, cfg)
        if not dev:
            approved = json.loads((args.root / "dev/summary.json").read_text())
            if (
                approved["heads"] != hashes
                or approved["questions"] != 1000
                or not approved["audit"]["unchanged"]
            ):
                raise ValueError("Incorrect weights or missing development audit")
        for start in range(0, len(data), args.shard_size):
            subset = data[start : start + args.shard_size]
            part = dest / f"part_{start:06d}.json"
            identity = {
                "role": args.role,
                "heads": hashes,
                "plan_sha256": file_hash(PLAN),
                "ids": object_hash([[x["id"], x["image_id"]] for x in subset]),
                "plain": args.plain,
            }
            if part.exists() and args.resume:
                raw = json.loads(part.read_text())
                if raw["identity"] != identity or len(raw["scores"]) != len(subset):
                    raise ValueError("Incompatible previous shard")
            else:
                stats = {}
                ds = Questions(subset, proc, base)
                items = encode(engine, original, heads, ds, stats, dev)
                score_features(engine.model, items, stats, args.plain)
                current = score_answers(items, ds, engine, base, stats, args.plain, names=NAMES)
                for row, item in zip(current, items, strict=True):
                    row.update(item["stats"])
                    if dev:
                        for k in INTERVENTIONS:
                            row["intervene_" + k] = item["losses"]["intervene_" + k]
                raw = {
                    "identity": identity,
                    "scores": current,
                    "checks": stats,
                    "maps": [it["heat"] for it in items if "heat" in it],
                }
                del items
                atomic_json(part, raw)
            heat.extend(raw["maps"])
            scores.extend(raw["scores"])
            reports.append(raw["checks"])
            stamp("scored", len(scores), "of", len(data))
        audit["memory"] = memory_snapshot(torch.device("cuda"))
    if dev:
        crosscheck(scores)
        atomic_json(dest / "maps.json", heat[:4])
    totals = summarize(scores, dev=dev)
    totals.update(
        role=args.role,
        checks=reports,
        heads=hashes,
        audit=audit,
        plan_sha256=file_hash(PLAN),
        manifest_sha256=file_hash(Path(cfg["dev"])) if dev else RESERVE,
    )
    final = dest / "answers.csv"
    tmp = dest / "answers.partial"
    if tmp.exists():
        tmp.unlink()
    write_csv(tmp, scores)
    tmp.replace(final)
    atomic_json(dest / "summary.json", totals)
    stamp("complete", args.role, {k: v["correct"] for k, v in totals["by_model"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("dev", "reserve"))
    p.add_argument("--reserve", type=Path, default=ROOT / "data")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--output", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--shard-size", type=int, default=1536)
    p.add_argument("--plain", action="store_true")
    run(p.parse_args())
