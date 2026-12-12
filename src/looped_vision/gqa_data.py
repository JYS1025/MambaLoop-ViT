"""Small metadata manifests, lazy image encoding, and resumable sample order."""

import hashlib
import json
import os
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .data import prepare_vqa


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_manifest(path, *, dataset_kind="gqa", role=None):
    path = Path(path).resolve()
    records = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        for key in ["id", "image_id", "image", "question", "answer", "source_split", "dataset"]:
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"{path}:{number}: missing/non-string {key}")
        if row["dataset"] != dataset_kind:
            raise ValueError(f"Unexpected dataset kind: {row['dataset']}")
        if not isinstance(row.get("types", {}), dict):
            raise TypeError("Question types must be a mapping")
        expected = {"train": "train", "dev": "val", "final": "testdev"}.get(role)
        if expected and row["source_split"] != expected:
            raise ValueError(f"{role} requires source_split={expected}")
        if dataset_kind == "gqa" and row.get("is_balanced") is not True:
            raise ValueError("Only explicitly balanced GQA examples are supported")
        row["image"] = str((path.parent / row["image"]).resolve())
        if not Path(row["image"]).is_file():
            raise FileNotFoundError(row["image"])
        records.append(row)
    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("Empty manifest or duplicate question IDs")
    return records


def audit_manifests(**splits):
    """Verify actual bytes once per unique file, plus question/image identity."""
    hashes, summaries, seen = {}, {}, {}
    for split, records in splits.items():
        for row in records:
            path = row["image"]
            if path not in hashes:
                hashes[path] = file_hash(path)
            if row.get("image_sha256") and row["image_sha256"] != hashes[path]:
                raise ValueError(f"Image content changed: {path}")
        sets = {
            "question": {r["id"] for r in records},
            "image": {r["image_id"] for r in records},
            "content": {hashes[r["image"]] for r in records},
        }
        for other, previous in seen.items():
            for kind, values in sets.items():
                if values & previous[kind]:
                    raise ValueError(f"{kind} overlap between {other} and {split}")
        seen[split] = sets
        canonical = [{**r, "actual_image_sha256": hashes[r["image"]]} for r in records]
        summaries[split] = {
            "questions": len(records),
            "images": len(sets["image"]),
            "fingerprint": object_hash(canonical),
            "question_ids": sorted(sets["question"]),
            "image_ids": sorted(sets["image"]),
            "image_hashes": sorted(sets["content"]),
        }
    return summaries


class VQADataset(Dataset):
    """Retain only records/processor; no encoded image is cached in host RAM."""

    def __init__(self, records, processor, config, *, include_prompt=False):
        self.records = records
        self.processor = processor
        self.config = config
        self.include_prompt = include_prompt

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        example = {**record, "question": record["question"] + self.config["prompt_suffix"]}
        full, prompt = prepare_vqa(
            self.processor,
            example,
            self.config["image_resolution"],
            torch.device("cpu"),
            self.config["max_answer_tokens"],
            self.config["max_nonimage_tokens"],
        )
        item = {"index": index, "id": record["id"], "full": full}
        item["profile"] = {
            "sequence_length": full["input_ids"].shape[1],
            "supervised_tokens": int(full["labels"].ne(-100).sum()),
            "image_grid_thw": full["image_grid_thw"].tolist(),
        }
        if self.include_prompt:
            item["prompt"] = prompt
        return item


class EpochOrder(Sampler):
    """The trainer owns the cursor; DataLoader prefetch never advances it."""

    def __init__(self, size, seed, epoch=0, start=0, *, shuffle=True):
        if not 0 <= start <= size:
            raise ValueError("Invalid sample cursor")
        self.size, self.seed, self.epoch, self.start, self.shuffle = size, seed, epoch, start, shuffle

    def __iter__(self):
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            order = torch.randperm(self.size, generator=generator).tolist()
        else:
            order = list(range(self.size))
        yield from order[self.start :]

    def __len__(self):
        return self.size - self.start


def one_example(items):
    if len(items) != 1:
        raise ValueError("Single-image VLM runner requires microbatch=1")
    return items[0]


def make_loader(dataset, config, *, epoch=0, start=0, shuffle=True):
    workers = config["num_workers"]
    kwargs = {}
    if workers:
        kwargs.update(prefetch_factor=2, multiprocessing_context="spawn")
    return DataLoader(
        dataset,
        batch_size=1,
        sampler=EpochOrder(len(dataset), config["seed"], epoch, start, shuffle=shuffle),
        collate_fn=one_example,
        num_workers=workers,
        pin_memory=config.get("pin_memory", True),
        generator=torch.Generator().manual_seed(config["seed"] + epoch),
        **kwargs,
    )


def prepare_gqa(arguments):
    """Select final first, reserve its entire source image set, then dev/train."""
    out = Path(arguments.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any((out / f"{s}.jsonl").exists() for s in ["train", "dev", "final"]):
        raise FileExistsError("Use a fresh manifest directory to preserve sample IDs")
    reserved, selected, sources = set(), {}, {}
    for offset, (role, source_split, source, size) in enumerate(
        [
            ("final", "testdev", arguments.test_questions, arguments.test_size),
            ("dev", "val", arguments.dev_questions, arguments.dev_size),
            ("train", "train", arguments.train_questions, arguments.train_size),
        ]
    ):
        source = Path(source).resolve()
        questions = json.loads(source.read_text())
        if not isinstance(questions, dict):
            raise TypeError("Expected the official questionId -> annotation dictionary")
        if "balanced" not in source.name.lower() and any("isBalanced" not in q for q in questions.values()):
            raise ValueError("Missing isBalanced metadata in a non-balanced source filename")
        balanced = {str(k): q for k, q in questions.items() if q.get("isBalanced", True)}
        candidates = sorted(k for k, q in balanced.items() if str(q["imageId"]) not in reserved)
        if size < 1 or size > len(candidates):
            raise ValueError(f"{role}: requested {size}, only {len(candidates)} disjoint candidates")
        ids = random.Random(arguments.seed + offset).sample(candidates, size)
        rows = []
        for qid in ids:
            q = balanced[qid]
            image_id = str(q["imageId"])
            image = (Path(arguments.images) / f"{image_id}.jpg").resolve()
            row = {
                "id": qid,
                "image_id": image_id,
                "image": os.path.relpath(image, out),
                "question": q["question"],
                "answer": q["answer"],
                "types": q.get("types", q.get("type", {})),
                "source_split": source_split,
                "dataset": "gqa",
                "is_balanced": True,
            }
            if not arguments.plan_only:
                row["image_sha256"] = file_hash(image)
            rows.append(row)
        selected[role] = rows
        sources[role] = {
            "path": str(source),
            "sha256": file_hash(source),
            "balanced_questions": len(balanced),
            "excluded_for_image_overlap": len(balanced) - len(candidates),
            "selected": size,
        }
        # Reserve every test-dev source image, allowing a future full test-dev
        # evaluation without additional training-image contamination.
        if role == "final":
            reserved.update(str(q["imageId"]) for q in balanced.values())
        else:
            reserved.update(r["image_id"] for r in rows)
    qids = [r["id"] for rows in selected.values() for r in rows]
    if len(set(qids)) != len(qids):
        raise ValueError("Question IDs overlap across splits")
    if not arguments.plan_only:
        absolute = {
            s: [{**r, "image": str((out / r["image"]).resolve())} for r in rows]
            for s, rows in selected.items()
        }
        audit_manifests(**absolute)
    for split, rows in selected.items():
        (out / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "selection.json").write_text(
        json.dumps({"seed": arguments.seed, "plan_only": arguments.plan_only, "sources": sources}, indent=2)
        + "\n"
    )
    (out / "required_images.txt").write_text(
        "\n".join(sorted({r["image_id"] + ".jpg" for rows in selected.values() for r in rows})) + "\n"
    )
