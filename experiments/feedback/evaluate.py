"""Score matched feedback checkpoints and evaluate a validation-selected pair on the reserved questions."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from looped_vision.gqa_data import file_hash, object_hash
from looped_vision.trainer import atomic_json
from looped_vision.training import memory_snapshot

from .data import DEFAULT, configuration, records
from .decode import FrozenDecoder
from .inference import generate, inputs
from .runtime import Questions, cuda_batch, load, loss
from .statistics_gqa import select_checkpoint, summarize
from .train import ARMS, source_hashes


def stamp(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def tag(step, arm):
    return "base" if arm == "base" else f"{arm}_{step}"


def heads_for(engine, cfg, folder, steps):
    heads = {}
    hashes = {}
    for step in steps:
        path = folder / f"heads_{step:06d}.pt"
        payload = torch.load(path, map_location="cpu", weights_only=True)
        ident = payload["identity"]
        if payload["seen"] != step or ident["config"] != cfg or ident["code"] != source_hashes():
            raise ValueError("Mismatched checkpoint, code or data")
        hashes[step] = file_hash(path)
        for key in ARMS:
            head = engine.new_head(cfg)
            state = {k[len(key) + 1 :]: v for k, v in payload["heads"].items() if k.startswith(key + ".")}
            head.load_state_dict(state)
            head.requires_grad_(False).eval()
            heads[tag(step, key)] = head
    return heads, hashes


def cpu_text(batch):
    return {k: t.clone() for k, t in batch.items() if k != "pixel_values"}


def grouped_images(ds):
    """Visit each image once per shard, carrying the index for restoring question order."""
    order = sorted(range(len(ds)), key=lambda i: ds.records[i]["image_id"])
    loader = DataLoader(ds, batch_size=None, sampler=order, num_workers=2)
    previous = None
    for i, item in zip(order, loader, strict=True):
        row = ds.records[i]
        if row["id"] != item["id"] or "labels" in item["prompt"]:
            raise ValueError("Mismatched question or labels in generation prompt")
        grid = tuple(item["profile"]["image_grid_thw"][0])
        key = (row["image_id"], grid)
        yield i, row, item, grid, key != previous
        previous = key


def scoring_item(row, item, features, **extra):
    return {
        "question_id": row["id"],
        "image_id": row["image_id"],
        "full": cpu_text(item["full"]),
        "prompt": cpu_text(item["prompt"]),
        "features": features,
        **extra,
    }


def original_pixels(item, row, processor, base):
    if item.get("pixels") is not None:
        return item["pixels"]
    # For image-disjoint evaluations we omit duplicate pixel tensors from CPU memory.
    raw, question = inputs(processor, base, row["image"], row["question"])
    if ("question" in item and not torch.equal(question, item["question"])) or any(
        not torch.equal(raw[k], v) for k, v in item["prompt"].items()
    ):
        raise ValueError("Reconstructed prompt changed")
    return raw["pixel_values"]


def baseline(engine, pixels, grid, item, checked):
    seen = engine.observe(pixels, grid)
    ref = engine.merge(seen)[0]
    if grid not in checked:
        native = engine.model.model.visual(
            pixels, grid_thw=item["prompt"]["image_grid_thw"].cuda(), return_dict=True
        )
        torch.testing.assert_close(ref, native.pooler_output, atol=0, rtol=0)
        checked.add(grid)
    return seen, ref.bfloat16().cpu()


def encode(engine, ds, heads, audit, *, retain_pixels=True):
    """Group requests by image. The frozen first pass can be reused across questions."""
    items = {}
    checks = set()
    before = time.perf_counter()
    for i, (_, r, item, grid, fresh) in enumerate(grouped_images(ds)):
        if fresh:
            pixels = item["prompt"]["pixel_values"].clone()
            observed, base = baseline(engine, pixels.cuda(), grid, item, checks)
        q = item["question_ids"].cuda()
        features = {"base": base}
        diagnostics = {}
        for k, h in heads.items():
            f, g, d = engine.merge(observed, q, h, k.split("_")[0])
            gates = g.sigmoid()
            diagnostics[k] = torch.stack([gates.mean(), gates.std(unbiased=False), d.square().mean().sqrt()])
            features[k] = f.bfloat16().cpu()
        summary = {k: t.cpu().tolist() for k, t in diagnostics.items()}
        items[r["id"]] = scoring_item(
            r,
            item,
            features,
            pixels=pixels if retain_pixels else None,
            question=item["question_ids"].clone(),
            diagnostics=summary,
        )
        if (i + 1) % 500 == 0:
            stamp("encoded", i + 1, "elapsed", round(time.perf_counter() - before, 2))
    audit.update(vision_grid_checks=len(checks), vision_seconds=time.perf_counter() - before)
    if len(items) != len(ds):
        raise ValueError("Missing visual features")
    return [items[r["id"]] for r in ds.records]


def by_length(items, field):
    return sorted(items, key=lambda x: x[field]["input_ids"].shape[1])


def score_features(model, items, audit, plain):
    start = time.perf_counter()
    shapes = set()
    checks = 0
    dec = None if plain else FrozenDecoder(model)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for j, item in enumerate(by_length(items, "full")):
            data = cuda_batch(item["full"])
            seq = data["input_ids"].shape[1]
            fresh = seq not in shapes
            shapes.add(seq)
            if not plain:
                dec.prepare(data)
            item["losses"] = {}
            for n, (key, f) in enumerate(item["features"].items()):
                visual = f.cuda()
                value = loss(model, data, visual) if plain else dec.apply(visual)
                if not plain and ((fresh and n == 0) or j % 200 == 0):
                    native = loss(model, data, visual)
                    torch.testing.assert_close(value, native, atol=2e-6, rtol=0)
                    checks += 1
                item["losses"][key] = float(value)
            if (j + 1) % 500 == 0:
                stamp("NLL", j + 1, "elapsed", round(time.perf_counter() - start, 2))
    audit.update(loss_shapes=len(shapes), loss_checks=checks, loss_seconds=time.perf_counter() - start)


def score_nll(model, items, steps, audit, plain):
    score_features(model, items, audit, plain)
    scores = {
        step: {arm: float(np.mean([x["losses"][tag(step, arm)] for x in items])) for arm in ["base", *ARMS]}
        for step in steps
    }
    for step, v in scores.items():
        stamp("losses", step, v)
    return scores


def native_tokens(engine, prompt, pixels, feature, cap):
    """Substitute the evaluated visual sequence, then run unmodified greedy generation."""
    used = []

    def substitute(_module, _args, result):
        if result.pooler_output.shape != feature.shape:
            raise ValueError("Merger layout changed")
        used.append(True)
        result.pooler_output = feature.to(result.pooler_output.dtype)
        return result

    if "labels" in prompt:
        raise ValueError("No teacher forcing in greedy decoding")
    handle = engine.model.model.visual.register_forward_hook(substitute)
    try:
        result = engine.model.generate(
            **prompt, pixel_values=pixels.cuda(), do_sample=False, max_new_tokens=cap, use_cache=True
        )
    finally:
        handle.remove()
    if len(used) != 1:
        raise ValueError("Expected exactly one call to the visual interface")
    return result[0, prompt["input_ids"].shape[1] :].tolist()


def score_answers(items, ds, engine, base, audit, plain, *, names, comparisons=()):
    """Compare decoded strings in memory. Only indicators enter the result rows."""
    before = time.monotonic()
    sources = {r["id"]: r for r in ds.records}
    shapes = set()
    checked = fallback = 0
    decoder = None if plain else FrozenDecoder(engine.model, greedy=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, item in enumerate(by_length(items, "prompt")):
            data = cuda_batch(item["prompt"])
            n = data["input_ids"].shape[-1]
            fresh = n not in shapes
            shapes.add(n)
            if decoder is not None:
                decoder.prepare(data)
            qid = item["question_id"]
            row = {"question_id": qid, "image_id": item["image_id"]}
            answers = {}
            for j, k in enumerate(names):
                f = item["features"][k].cuda()
                ids = None if plain else decoder.apply(f)
                if ids is None or (fresh and j == len(shapes) % len(names)) or i % 100 == 0:
                    pixels = original_pixels(item, sources[qid], ds.processor, base)
                    expected = native_tokens(engine, data, pixels, f, base["max_new_tokens"])
                    if ids is not None:
                        if ids != expected:
                            raise ValueError("Inconsistent greedy decoding")
                        checked += 1
                    elif not plain:
                        fallback += 1
                    ids = expected
                guess = ds.processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
                answers[k] = guess
                row[k + "_correct"] = int(guess == sources[qid]["answer"])
                row[k + "_nll"] = item["losses"][k]
                row[k + "_tokens"] = len(ids)
            for k, ref in comparisons:
                row[k + "_answer_changed"] = int(answers[k] != answers[ref])
                row[k + "_visual_equal"] = int(torch.equal(item["features"][k], item["features"][ref]))
            item["row"] = row
            if (i + 1) % 500 == 0:
                stamp("greedy", i + 1, "seconds", round(time.monotonic() - before))
    audit.update(
        greedy_seconds=time.monotonic() - before,
        prompt_lengths=len(shapes),
        greedy_checks=checked,
        prefix_fallbacks=fallback,
    )
    return [item["row"] for item in items]


def generate_answers(
    engine, processor, items, heads, selected, records_by_id, base_cfg, archive, audit, plain
):
    start = time.perf_counter()
    dec = None if plain else FrozenDecoder(engine.model, greedy=True)
    shapes = set()
    live = fallback = 0
    cap = base_cfg["max_new_tokens"]
    assert cap == 32
    choices = ["base", *ARMS]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for j, item in enumerate(by_length(items, "prompt")):
            data = cuda_batch(item["prompt"])
            seq = data["input_ids"].shape[1]
            fresh = seq not in shapes
            shapes.add(seq)
            if not plain:
                dec.prepare(data)
            qid = item["question_id"]
            strings = {}
            row = {"question_id": qid, "image_id": item["image_id"]}
            for i, arm in enumerate(choices):
                key = tag(selected, arm)
                token_ids = None if plain else dec.apply(item["features"][key].cuda())
                if token_ids is None or (fresh and i == len(shapes) % len(choices)) or j % 100 == 0:
                    pixels = original_pixels(item, records_by_id[qid], processor, base_cfg)
                    prompt = {**data, "pixel_values": pixels.cuda()}
                    expected = generate(engine, heads.get(key), arm, item["question"].cuda(), prompt, cap)
                    if token_ids is not None:
                        if token_ids != expected:
                            raise AssertionError(("generation mismatch", qid, arm, seq))
                        live += 1
                    elif not plain:
                        fallback += 1
                    token_ids = expected
                raw = processor.tokenizer.decode(token_ids, skip_special_tokens=True)
                if archive is not None and arm == "base":
                    prior = archive[qid]
                    if prior["raw_prediction"] != raw or prior["generated_tokens"] != len(token_ids):
                        raise AssertionError(("baseline generation mismatch", qid))
                strings[arm] = raw.strip()
                row[arm + "_nll"] = item["losses"][key]
                row[arm + "_correct"] = int(strings[arm] == records_by_id[qid]["answer"])
                row[arm + "_tokens"] = len(token_ids)
                row[arm + "_cap"] = int(
                    len(token_ids) == cap and token_ids[-1] != processor.tokenizer.eos_token_id
                )
                if arm != "base":
                    for k, v in zip(
                        ("gate", "gate_std", "rms_correction"), item["diagnostics"][key], strict=True
                    ):
                        row[arm + "_" + k] = v
            for k, b in [("direct", "base"), ("loop", "base"), ("loop", "direct")]:
                row[k + "_same_" + b] = int(strings[k] == strings[b])
            item["row"] = row
            if (j + 1) % 500 == 0:
                stamp(
                    "greedy",
                    j + 1,
                    "live",
                    live,
                    "fallback",
                    fallback,
                    "s",
                    round(time.perf_counter() - start, 1),
                )
    audit.update(
        greedy_seconds=time.perf_counter() - start,
        greedy_checks=live,
        prefix_fallbacks=fallback,
        prompt_lengths=len(shapes),
        archived_base_matches=len(items) if archive is not None else 0,
    )
    return [x["row"] for x in items]


def selection(path, cfg, folder, *, require_all=False):
    if not path:
        raise ValueError("Held-out evaluation requires a full validation selection")
    meta = json.loads(Path(path).read_text())
    if (
        meta["role"] != "dev"
        or meta["limited"]
        or meta["config_hash"] != object_hash(cfg)
        or meta["questions"] != 1000
    ):
        raise ValueError("Invalid validation record")
    if require_all and set(meta["losses"]) != set(map(str, cfg["milestones"])):
        raise ValueError("Final scoring requires every registered development milestone")
    step = int(select_checkpoint(meta["losses"]))
    if step != meta["selected"] or meta["head_sha256"][str(step)] != file_hash(
        folder / f"heads_{step:06d}.pt"
    ):
        raise ValueError("Selection or checkpoint changed")
    return step


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(cfg, opts):
    root = opts.output
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Use a fresh evaluation directory")
    root.mkdir(parents=True, exist_ok=True)
    role = opts.role
    if role == "dev":
        steps = opts.steps or cfg["milestones"]
    else:
        if opts.limit or opts.steps or opts.loss_only:
            raise ValueError("Only the validation-selected checkpoint may enter final evaluation")
        steps = [selection(opts.selection, cfg, opts.run, require_all=True)]
    if role == "independent":
        from .replication import read

        rows = read(opts.independent_data, opts.independent_sha256)
    else:
        rows = records(cfg, role)
    if opts.limit:
        if opts.limit < 1:
            raise ValueError("Invalid sample limit")
        rows = rows[: opts.limit]
    with load(cfg) as (engine, proc, base, audit), torch.inference_mode():
        heads, digests = heads_for(engine, cfg, opts.run, steps)
        prior = None
        if role == "dev":
            path = Path(cfg["base_checkpoint"]).parent.parent / "dev_step_012500.json"
            meta = json.loads(path.read_text())
            prior = {r["questionId"]: r for r in meta["predictions"]}
        dataset = Questions(rows, proc, base)
        items = encode(engine, dataset, heads, audit, retain_pixels=role != "independent")
        scores = score_nll(engine.model, items, steps, audit, opts.plain)
        if (
            prior is not None
            and not opts.limit
            and abs(scores[steps[0]]["base"] - meta["metrics"]["answer_nll"]) > 2e-6
        ):
            raise AssertionError("Historical K=1 answer loss changed")
        selected = select_checkpoint(scores) if role == "dev" else steps[0]
        report = {
            "role": role,
            "limited": bool(opts.limit),
            "config_hash": object_hash(cfg),
            "questions": len(rows),
            "losses": scores,
            "selected": selected,
            "head_sha256": digests,
            "plain": opts.plain,
            "compute_blocks": {"base": 24, "direct": 24, "loop": 24 + cfg["stop"] - cfg["start"]},
        }
        if role == "independent":
            report["manifest_sha256"] = opts.independent_sha256
        if opts.selection is not None:
            report["dev_summary_sha256"] = file_hash(opts.selection)
        values = [dict(question_id=i["question_id"], image_id=i["image_id"], **i["losses"]) for i in items]
        write_csv(root / "losses.csv", values)
        if not opts.loss_only:
            results = generate_answers(
                engine,
                proc,
                items,
                heads,
                selected,
                {r["id"]: r for r in rows},
                base,
                prior,
                audit,
                opts.plain,
            )
            write_csv(root / "answers.csv", results)
            report.update(summarize(results))
        audit["memory"] = memory_snapshot(torch.device("cuda"))
    report["audit"] = audit
    atomic_json(root / "summary.json", report)
    stamp("complete", root, json.dumps(report.get("by_model", {})))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=DEFAULT)
    ap.add_argument("--run", type=Path, default=Path("artifacts/feedback/run"))
    ap.add_argument("--role", choices=["dev", "final", "independent"], default="dev")
    ap.add_argument("--independent-data", type=Path, default=Path("artifacts/feedback/independent"))
    ap.add_argument(
        "--independent-sha256", help="SHA-256 of the extra validation manifest, fixed before evaluation"
    )
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--steps", type=int, nargs="+")
    ap.add_argument("--selection", type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--loss-only", action="store_true")
    ap.add_argument("--plain", action="store_true")
    args = ap.parse_args()
    run(configuration(args.config), args)
