"""GPU checks with train data only. Never saves optimized parameters."""

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from looped_vision.model_runtime import seed_all
from looped_vision.trainer import atomic_json
from looped_vision.training import answer_token_loss, memory_snapshot

from .data import DEFAULT, configuration, records
from .encoder import grounding_loss
from .runtime import Questions, cuda_batch, load, loss


def check(cfg, steps):
    samples = records(cfg, "train")[:2]
    report = {"tests": []}
    with load(cfg, train=True) as (engine, proc, base, audit):
        seed_all(cfg["seed"])
        head = engine.new_head(cfg)
        report["parameters"] = sum(p.numel() for p in head.parameters())
        ds = Questions(samples, proc, base, train=True)
        data = []
        for i in range(len(ds)):
            item = ds[i]
            full = cuda_batch(item["full"])
            x = engine.observe(full["pixel_values"], item["profile"]["image_grid_thw"][0])
            q = item["question_ids"].cuda()
            expected = engine.model.model.visual(
                full["pixel_values"], grid_thw=full["image_grid_thw"], return_dict=True
            ).pooler_output
            target = item["target"]
            data.append((x, q, full, None if target is None else target.cuda()))
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                ref = answer_token_loss(engine.model, full)
                for arm in ["base", "direct", "loop"]:
                    feat, _, d = engine.merge(x, q, None if arm == "base" else head, arm)
                    if d is not None:
                        assert torch.count_nonzero(d) == 0
                    torch.testing.assert_close(feat, expected, rtol=0, atol=0)
                    ce = loss(engine.model, full, feat)
                    torch.testing.assert_close(ce, ref, rtol=0, atol=0)
            report["tests"].append({"id": item["id"], "k1_nll": ref.item(), "exact": True})
        print("native and injected outputs bitwise equal", report, flush=True)
        for arm in ["direct", "loop"]:
            current = copy.deepcopy(head)
            opt = torch.optim.AdamW(current.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
            watch = []
            x, q, full, target = data[0]
            for i in range(steps):
                start = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                feat, g, d = engine.merge(x, q, current, arm)
                ce = loss(engine.model, full, feat)
                if i == 0:
                    # With no auxiliary loss, task gradients must cross the frozen decoder.
                    ce.backward()
                else:
                    (ce + cfg["grounding_weight"] * grounding_loss(g, target)).backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    current.parameters(), cfg["max_grad_norm"], error_if_nonfinite=True
                )
                assert current.direction.weight.grad.norm().item() > 0
                assert not any(p.grad is not None for p in engine.model.parameters())
                opt.step()
                torch.cuda.synchronize()
                watch.append(
                    {
                        "nll": ce.item(),
                        "norm": norm.item(),
                        "rms_update": d.detach().square().mean().sqrt().item(),
                        "gate": g.detach().sigmoid().mean().item(),
                        "seconds": time.perf_counter() - start,
                    }
                )
                print(arm, i, watch[-1], flush=True)
            assert watch[-1]["rms_update"] > 0 and watch[-1]["nll"] < watch[0]["nll"]
            report[arm] = watch
        report["memory"] = memory_snapshot(torch.device("cuda"))
    return {**report, **audit}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=DEFAULT)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--out", type=Path, default=Path("artifacts/feedback/preflight.json"))
    opts = ap.parse_args()
    result = check(configuration(opts.config), opts.steps)
    atomic_json(opts.out, result)
    print(json.dumps(result["memory"]))
