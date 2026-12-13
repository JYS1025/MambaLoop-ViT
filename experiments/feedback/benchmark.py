"""Compare frozen-decoder replay against independent eager updates on train examples."""

import argparse
import time
from pathlib import Path

import torch

from looped_vision.trainer import atomic_json
from looped_vision.training import memory_snapshot

from .data import DEFAULT, configuration, records
from .replay import LanguageReplay
from .runtime import Questions, load
from .train import ARMS, build, train_one


def equal(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            equal(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        for u, v in zip(a, b, strict=True):
            equal(u, v)
    elif torch.is_tensor(a):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    else:
        assert a == b


def benchmark(cfg, lengths):
    rows = records(cfg, "train")[:2048]
    with load(cfg, train=True) as (engine, proc, base, audit):
        eager, old = build(engine, cfg)
        replay, new = build(engine, cfg)
        data = Questions(rows, proc, base, train=True)
        wanted = set(lengths)
        fixed = {}
        for i in range(len(data)):
            item = data[i]
            n = item["profile"]["sequence_length"]
            if n in wanted:
                fixed.setdefault(n, []).append(item)
                if len(fixed[n]) == 2:
                    wanted.remove(n)
            if not wanted:
                break
        assert not wanted, wanted
        accelerator = LanguageReplay(engine.model, lengths, cfg["batch"])
        accelerator.warmed = True  # The eager reference already warmed the cache
        timings = {}
        for j, n in enumerate(lengths):
            # Reference step and optimized step both start from the same weights.
            # Run two independent samples of the same length after warm-up.
            item = fixed[n][0]
            ref = train_one(engine, eager, item, cfg)
            fast = train_one(engine, replay, item, cfg, accelerator)
            equal(ref, fast)
            equal([p.grad for p in eager.parameters()], [p.grad for p in replay.parameters()])
            for k in ARMS:
                for optim in [old[k], new[k]]:
                    optim.step()
                    optim.zero_grad(set_to_none=True)
                equal(old[k].state_dict(), new[k].state_dict())
            equal(eager.state_dict(), replay.state_dict())
            each = []
            for mod, acc in [(eager, None), (replay, accelerator)]:
                torch.cuda.synchronize()
                t = time.monotonic()
                st = train_one(engine, mod, fixed[n][1], cfg, acc)
                torch.cuda.synchronize()
                each.append(time.monotonic() - t)
                if acc is None:
                    ref = st
                else:
                    equal(ref, st)
            equal([p.grad for p in eager.parameters()], [p.grad for p in replay.parameters()])
            timings[n] = {
                "eager_s": each[0],
                "candidate_s": each[1],
                "captured": n in accelerator.by_length,
                "peak_gib": torch.cuda.max_memory_reserved() / 2**30,
                "identical": True,
            }
            print("validated", n, timings[n], flush=True)
            eager.zero_grad(set_to_none=True)
            replay.zero_grad(set_to_none=True)
            if n not in accelerator.by_length:
                break
        audit.update(stats=accelerator.stats(), timings=timings, memory=memory_snapshot(torch.device("cuda")))
    return audit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT)
    p.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        default=[
            166,
            165,
            167,
            169,
            168,
            170,
            162,
            171,
            163,
            164,
            161,
            172,
            173,
            174,
            175,
            176,
            180,
            179,
            177,
            181,
            160,
            178,
            183,
            182,
            184,
            185,
            186,
            187,
            188,
            159,
            189,
            190,
        ],
    )
    p.add_argument("--output", type=Path, default=Path("artifacts/feedback/benchmark.json"))
    args = p.parse_args()
    audit = benchmark(configuration(args.config), args.lengths)
    atomic_json(args.output, audit)
    print(audit["stats"])
