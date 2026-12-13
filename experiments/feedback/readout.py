"""Frozen encoder probe on question-dependent foreground coverage. See readout_plan.md."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from looped_vision.gqa_data import file_hash, object_hash
from looped_vision.trainer import atomic_json
from looped_vision.training import memory_snapshot

from .data import configuration, records
from .diagnose import validation_boxes
from .encoder import patch_targets
from .evaluate import heads_for, selection, stamp, tag, write_csv
from .inference import inputs
from .readout_stats import NAMES, readout_summary, soft_auc
from .replication import read
from .runtime import load


def training_subset(rows, step=24000, count=2000):
    """Reject images seen by the selected heads and select before looking at model outputs."""
    used = {r["image_id"] for r in rows[:step]}
    selected = []
    for r in rows[step:]:
        if r["image_id"] in used or not r.get("boxes"):
            continue
        if r["source_split"] != "train":
            raise ValueError("Only training annotations may fit the probes")
        selected.append(r)
        used.add(r["image_id"])
        if len(selected) == count:
            return selected
    raise ValueError("Insufficient distinct training images")


class Inputs(Dataset):
    """Keep all labels and boxes out of the encoder path."""

    def __init__(self, rows, proc, base):
        self.items = [(r["image"], r["question"]) for r in rows]
        self.proc, self.base = proc, base

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        prompt, ids = inputs(self.proc, self.base, *self.items[i])
        return prompt["pixel_values"], prompt["image_grid_thw"][0], ids


def centered(data):
    x = data.double()
    if x.ndim != 2:
        raise ValueError("Expected one [tokens, channels] matrix")
    return F.normalize(x - x.mean(0), dim=-1, eps=1e-12)


class Ridge:
    """Sufficient statistics for a fixed per-image objective in FP64."""

    def __init__(self):
        self.cov = self.cross = None

    def add(self, x, y):
        if x.shape[0] != len(y) or x.dtype != torch.float64 or y.ndim != 1:
            raise ValueError("Incorrect probe inputs")
        if self.cov is None:
            self.cov = torch.eye(x.shape[1], device=x.device, dtype=x.dtype) * 0.1
            self.cross = x.new_zeros(x.shape[1])
        labels = y.to(device=x.device, dtype=x.dtype)
        self.cov.addmm_(x.T, x, alpha=1 / len(y))
        self.cross.addmv_(x.T, labels - labels.mean(), alpha=1 / len(y))

    def fit(self):
        if self.cov is None:
            raise ValueError("No training examples")
        weights = torch.linalg.solve(self.cov, self.cross)
        torch.testing.assert_close(self.cov @ weights, self.cross, rtol=1e-7, atol=1e-9)
        return weights


def study(engine, heads, data, rows, boxes, weights=None):
    ridge = {k: Ridge() for k in heads} if weights is None else None
    out = []
    for j, (pixels, grid, q) in enumerate(DataLoader(data, batch_size=None, num_workers=2)):
        dims = tuple(grid.tolist())
        current = rows[j]
        qid = current["id"]
        # The mask is used only by the offline probe, never by the tower.
        truth = patch_targets(boxes[qid], *dims[1:])
        if truth is None:
            continue
        coverage = truth.double().reshape(-1, 4).mean(1)
        row = {
            "question_id": qid,
            "image_id": current["image_id"],
            "positions": len(coverage),
            "coverage": float(coverage.mean()),
        }
        observation = engine.observe(pixels.cuda(), dims)
        ids = q.cuda()
        for key, head in heads.items():
            arm = key.removesuffix("43")
            x = centered(engine.merge(observation, ids if head else None, head, arm)[0])
            if len(x) != len(coverage):
                raise AssertionError("Merge order mismatch")
            if ridge is not None:
                ridge[key].add(x, coverage)
            else:
                scores = (x @ weights[key]).cpu().numpy()
                row[key] = soft_auc(scores, coverage.numpy())
        out.append(row)
        if len(out) % 500 == 0:
            stamp("fitting" if ridge else "ranking", len(out), "source index", j)
    return out, {k: p.fit() for k, p in ridge.items()} if ridge else None


def run(args):
    cfg = configuration()
    alt = configuration(Path(__file__).with_name("seed43.json"))
    if alt != {**cfg, "seed": 43, "milestones": [24000]}:
        raise ValueError("Expected only the fixed initialization change")
    train = training_subset(records(cfg, "train"))
    extra = read(args.independent_data, args.independent_sha256)
    if {r["image_id"] for r in extra} & {r["image_id"] for r in train}:
        raise AssertionError("Readout train and evaluation overlap")
    eval_boxes = validation_boxes(extra, args.annotations, args.scenes)
    train_boxes = {r["id"]: r["boxes"] for r in train}
    args.output.mkdir(exist_ok=False, parents=True)
    digests = {}
    with load(cfg) as (engine, proc, base, audit), torch.inference_mode():
        heads = {"base": None}
        for source, trial, suffix in [(args.root, cfg, ""), (args.root / "seed43", alt, "43")]:
            checkpoint = selection(source / "dev/summary.json", trial, source / "run", require_all=True)
            if checkpoint != 24000:
                raise AssertionError("Readout protocol requires fixed 24K checkpoint")
            modules, info = heads_for(engine, trial, source / "run", [checkpoint])
            digests[str(trial["seed"])] = info[checkpoint]
            for arm in ("direct", "loop"):
                heads[arm + suffix] = modules[tag(checkpoint, arm)]
        if tuple(heads) != NAMES:
            raise AssertionError("Expected both pairs and one shared base")
        used, weights = study(engine, heads, Inputs(train, proc, base), train, train_boxes)
        out, _ = study(engine, heads, Inputs(extra, proc, base), extra, eval_boxes, weights)
        audit.update(memory=memory_snapshot(torch.device("cuda")))
    result = readout_summary(out)
    result.update(
        audit=audit,
        head_sha256=digests,
        plan_sha256=file_hash(Path(__file__).with_name("readout_plan.md")),
        train_selected_sha256=object_hash([r["id"] for r in train]),
        train_selected=len(train),
        train_used=len(used),
        evaluated_source=len(extra),
        manifest_sha256=args.independent_sha256,
        probe_channels=len(weights["base"]),
        ridge=0.1,
    )
    write_csv(args.output / "fit.csv", used)
    write_csv(args.output / "ranking.csv", out)
    atomic_json(args.output / "summary.json", result)
    stamp("readout", len(out), result["mean_auc"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("artifacts/feedback"))
    p.add_argument("--scenes", type=Path, default=Path("artifacts/feedback/sceneGraphs.zip"))
    p.add_argument(
        "--annotations",
        type=Path,
        default=Path("artifacts/datasets/gqa_100k/annotations/val_balanced_questions.json"),
    )
    p.add_argument("--independent-data", type=Path, required=True)
    p.add_argument("--independent-sha256", required=True)
    p.add_argument("--output", type=Path, default=Path("artifacts/feedback/readout"))
    run(p.parse_args())
