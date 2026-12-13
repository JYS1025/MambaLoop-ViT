"""Reserve a balanced GQA validation question on each of 8,000 additional images."""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from looped_vision.gqa_data import audit_manifests, file_hash, object_hash, read_manifest
from looped_vision.trainer import atomic_json
from scripts.fetch_gqa import IMAGES, RangeArchive, fetch_member, mirror_archive

from .data import configuration, records

PLAN = Path(__file__).with_name("replication.md")
COUNT = 8000


def rank(text):
    return hashlib.sha256(text.encode()).digest()


def candidates(questions, used_images, used_questions):
    """Pick by identifier alone. Do not use the answer or question type."""
    best = {}
    for qid, r in questions.items():
        image = str(r["imageId"])
        if image in used_images or qid in used_questions or not r.get("isBalanced", True):
            continue
        key = rank("feedback-unseen-question-v1/" + qid)
        if image not in best or key < best[image][0]:
            best[image] = (key, qid)
    return [(im, best[im][1]) for im in sorted(best, key=lambda im: rank("feedback-unseen-v1/" + im))]


def existing(cfg):
    # Include the full earlier pool of examples plus the new train and test questions.
    root = Path("artifacts/gqa_100k")
    combined = [read_manifest(root / (role + ".jsonl"), role=role) for role in ("train", "dev", "final")]
    combined += [records(cfg, role) for role in ("train", "final")]
    pilot = Path("artifacts/gqa_pilot")
    if pilot.exists():
        combined.extend(
            read_manifest(pilot / (role + ".jsonl"), role=role) for role in ("train", "dev", "final")
        )
    return [r for block in combined for r in block]


def prepare(folder, workers):
    if workers < 1:
        raise ValueError("Positive concurrency required")
    cfg = configuration()
    prior = existing(cfg)
    used = {r["image_sha256"] for r in prior}
    dataset = Path("artifacts/datasets/gqa_100k")
    info = json.loads((dataset / "provenance.json").read_text())
    annotation = dataset / "annotations/val_balanced_questions.json"
    source = json.loads(Path("artifacts/gqa_100k/selection.json").read_text())["sources"]["dev"]["sha256"]
    if file_hash(annotation) != source:
        raise ValueError("Different GQA validation questions")
    questions = json.loads(annotation.read_text())
    pairs = candidates(questions, {r["image_id"] for r in prior}, {r["id"] for r in prior})
    if len(pairs) < COUNT:
        raise ValueError("Insufficient new images")
    print("eligible images", len(pairs), flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "val.jsonl"
    original = RangeArchive(IMAGES)
    paths = info["images_archive"], info["images_transport"]
    mirror, members = mirror_archive(original, None, "images.zip", cached_pair=paths)
    indexed = {Path(z.filename).stem: z for z in members if z.filename.endswith(".jpg")}

    def fetch(pair):
        im, qid = pair
        if not im.isascii() or not im.isalnum():
            raise ValueError("Bad image identifier")
        name = f"images/{im}.jpg"
        r = questions[qid]
        item = fetch_member(mirror, indexed[im], folder / name)
        return {
            "image": name,
            "image_id": im,
            "image_sha256": item["sha256"],
            "source_split": "val",
            "dataset": "gqa",
            "id": qid,
            "question": r["question"],
            "answer": r["answer"],
            "types": r["types"],
            "is_balanced": True,
        }

    selected = []
    skipped = []
    t = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            first = 0
            while len(selected) < COUNT:
                pending = pairs[first : first + min(128, COUNT - len(selected))]
                if not pending:
                    raise ValueError("Insufficient byte-unique images")
                for r in pool.map(fetch, pending):
                    h = r["image_sha256"]
                    if h in used:
                        skipped.append(r["image_id"])
                    else:
                        used.add(h)
                        selected.append(r)
                first += len(pending)
                if first % 512 == 0 or first == 128 or len(selected) == COUNT:
                    print(
                        "prepared",
                        len(selected),
                        "different images",
                        round(time.monotonic() - t, 1),
                        "seconds",
                        flush=True,
                    )
    finally:
        original.close()
        mirror.close()
    temp = target.with_suffix(".tmp")
    temp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected))
    check = read_manifest(temp, role="dev")
    # Rehash image bytes and compare all three identities against prior splits.
    audit = audit_manifests(prior=prior, new=check)
    if len(audit["new"]["image_hashes"]) != COUNT:
        raise ValueError("Repeated bytes in extra evaluation")
    os.replace(temp, target)
    meta = {
        "plan_sha256": file_hash(PLAN),
        "source_sha256": source,
        "manifest_sha256": file_hash(target),
        "image_archive": original.identity,
        "mirror": mirror.identity,
        "questions": COUNT,
        "images": COUNT,
        "available": len(pairs),
        "duplicates_skipped": len(skipped),
        "order_sha256": object_hash([r["id"] for r in selected]),
        "image_order_sha256": object_hash([r["image_id"] for r in selected]),
        "ordered_content_hash": object_hash([r["image_sha256"] for r in selected]),
        "disjoint": ["question_id", "image_id", "image_sha256"],
    }
    atomic_json(folder / "selection.json", meta)
    print("audited independent manifest", meta["manifest_sha256"])


def read(folder, expected):
    meta = json.loads((folder / "selection.json").read_text())
    path = folder / "val.jsonl"
    if (
        meta["plan_sha256"] != file_hash(PLAN)
        or file_hash(path) != meta["manifest_sha256"]
        or file_hash(path) != expected
    ):
        raise ValueError("Unexpected additional validation manifest")
    rows = read_manifest(path, role="dev")
    if len(rows) != COUNT or len({r["image_id"] for r in rows}) != COUNT or any("boxes" in r for r in rows):
        raise ValueError("Incorrect split")
    if any(file_hash(r["image"]) != r["image_sha256"] for r in rows):
        raise ValueError("Image content changed")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", type=Path, default=Path("artifacts/feedback/independent"))
    p.add_argument("--workers", type=int, default=4)
    options = p.parse_args()
    prepare(options.target, options.workers)
