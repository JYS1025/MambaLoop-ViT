"""Create matched continuation and held-out manifests from local GQA. Never export raw examples."""

import argparse
import hashlib
import json
import os
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image

from looped_vision.gqa_data import audit_manifests, file_hash, object_hash, read_manifest
from looped_vision.trainer import atomic_json

SCENES_URL = "https://downloads.cs.stanford.edu/nlp/data/gqa/sceneGraphs.zip"
SCENES_SHA256 = "59f6a3f6ac5227bac6cc615508e542dd546e309c7dbbdb666de05e42d7c51989"


def normalized(text):
    return " ".join(text.lower().split())


def sample(source, original, count, tag):
    """Hash rank questions, ignoring labels. Restrict to known images in this source split."""
    images = {r["image_id"]: r for r in original}
    old_ids = {r["id"] for r in original}
    seen = {(r["image_id"], normalized(r["question"])) for r in original}
    candidates = []
    for key, z in source.items():
        if key in old_ids or not z.get("isBalanced", True) or str(z["imageId"]) not in images:
            continue
        order = hashlib.sha256((tag + "/" + key).encode()).digest()
        candidates.append((order, key))
    rows = []
    for _, key in sorted(candidates):
        z = source[key]
        im = str(z["imageId"])
        identity = im, normalized(z["question"])
        if identity in seen:
            continue
        seen.add(identity)
        row = {k: images[im][k] for k in ["image", "image_id", "image_sha256", "source_split", "dataset"]}
        row.update(id=key, question=z["question"], answer=z["answer"], types=z["types"], is_balanced=True)
        if tag == "feedback-train-v1":
            refs = z["annotations"]
            row["object_ids"] = sorted(
                set(map(str, refs["question"].values())) | set(map(str, refs["answer"].values()))
            )
        rows.append(row)
        if len(rows) == count:
            return rows
    raise ValueError(f"Only {len(rows)} unique unseen questions for {tag}")


def train_boxes(records, archive):
    if not archive.exists():
        archive.parent.mkdir(exist_ok=True, parents=True)
        with urllib.request.urlopen(SCENES_URL, timeout=120) as src:
            data = src.read()
        if hashlib.sha256(data).hexdigest() != SCENES_SHA256:
            raise ValueError("GQA scene archive checksum mismatch")
        archive.write_bytes(data)
    if file_hash(archive) != SCENES_SHA256:
        raise ValueError("Invalid scene graph archive")
    with zipfile.ZipFile(archive) as src:
        scenes = json.loads(src.read("train_sceneGraphs.json"))
    sizes = {}
    mismatches = set()
    for r in records:
        if r["source_split"] != "train":
            raise ValueError("Only the train split may receive auxiliary supervision")
        im = r["image_id"]
        scene = scenes[im]
        w, h = scene["width"], scene["height"]
        if im not in sizes:
            with Image.open(r["image"]) as image:
                sizes[im] = image.size
        r["boxes"] = []
        ids = r.pop("object_ids")
        if sizes[im] != (w, h):
            mismatches.add(im)
            continue
        for oid in ids:
            obj = scene["objects"].get(oid)
            if obj is None:
                continue
            x1 = max(0.0, obj["x"] / w)
            y1 = max(0.0, obj["y"] / h)
            x2 = min(1.0, (obj["x"] + obj["w"]) / w)
            y2 = min(1.0, (obj["y"] + obj["h"]) / h)
            if x2 > x1 and y2 > y1:
                r["boxes"].append([x1, y1, x2, y2])
    return {
        "missing_or_size_mismatch_images": len(mismatches),
        "annotated_questions": sum(bool(r["boxes"]) for r in records),
    }


def prepare(source_dir, manifests, target, archive, size, test_size):
    if target.exists() and any(target.iterdir()):
        raise FileExistsError("Use a fresh directory for the selection")
    selection = json.loads((manifests / "selection.json").read_text())["sources"]
    existing = {
        role: read_manifest(manifests / (role + ".jsonl"), role=role) for role in ["train", "dev", "final"]
    }
    result = {}
    for role, tag, n, name in [
        ("final", "feedback-evaluation-v1", test_size, "testdev"),
        ("train", "feedback-train-v1", size, "train"),
    ]:
        source = source_dir / f"{name}_balanced_questions.json"
        if file_hash(source) != selection[role]["sha256"]:
            raise ValueError("Different question source")
        result[role] = sample(json.loads(source.read_text()), existing[role], n, tag)
    scene_info = train_boxes(result["train"], archive)
    # Original and new questions intentionally share source images within a split.
    # Across splits, require unique image IDs, file hashes and question IDs.
    evidence = audit_manifests(
        train=existing["train"] + result["train"],
        dev=existing["dev"],
        final=existing["final"] + result["final"],
    )
    target.mkdir(exist_ok=True, parents=True)
    meta = {
        "train_scenes_sha256": SCENES_SHA256,
        **scene_info,
        "original_and_continuation": {
            k: {x: v[x] for x in ("questions", "images")} for k, v in evidence.items()
        },
        "split_note": "No new question IDs or normalized (image, question) pairs repeat prior examples. Images recur within each split only.",
    }
    for role, records in result.items():
        path = target / (role + ".jsonl")
        with path.open("x") as stream:
            for r in records:
                stream.write(
                    json.dumps({**r, "image": os.path.relpath(r["image"], target)}, ensure_ascii=False) + "\n"
                )
        meta[role] = {
            "file_sha256": file_hash(path),
            "questions": len(records),
            "images": len({x["image_id"] for x in records}),
            "order_sha256": object_hash([r["id"] for r in records]),
        }
    meta["dev_sha256"] = file_hash(manifests / "dev.jsonl")
    atomic_json(target / "selection.json", meta)
    return meta


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--source-dir", type=Path, default=Path("artifacts/datasets/gqa_100k/annotations"))
    arg.add_argument("--manifests", type=Path, default=Path("artifacts/gqa_100k"))
    arg.add_argument("--target", type=Path, default=Path("artifacts/feedback/data"))
    arg.add_argument("--archive", type=Path, default=Path("artifacts/feedback/sceneGraphs.zip"))
    arg.add_argument("--size", type=int, default=32000)
    arg.add_argument("--test-size", type=int, default=8000)
    print(json.dumps(prepare(**vars(arg.parse_args())), indent=2))
