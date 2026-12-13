"""Build the untouched image reserve for the matched gate experiment."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.feedback.data import configuration
from experiments.feedback.replication import existing, read
from looped_vision.gqa_data import audit_manifests, file_hash, object_hash, read_manifest
from looped_vision.trainer import atomic_json
from scripts.fetch_gqa import IMAGES, RangeArchive, fetch_member, mirror_archive

INDEPENDENT = "a599adb5ca2cbe9f287e1c75371ad3288bb0b01302a6ffca32affe1415d928af"
PLAN = Path(__file__).with_name("protocol.md")


def groups(raw, prior):
    images = {r["image_id"] for r in prior}
    questions = {r["id"] for r in prior}
    pairs = {}
    for qid, r in sorted(raw.items()):
        key = str(r["imageId"])
        if key in images or qid in questions or not r.get("isBalanced", True):
            continue
        norm = " ".join(r["question"].casefold().split())
        pairs.setdefault(key, {}).setdefault(norm, qid)
    return {i: list(pairs[i].values()) for i in sorted(pairs)}


def prepare(target, first, workers):
    prior = existing(configuration()) + read(first, INDEPENDENT)
    used = {r["image_sha256"] for r in prior}
    dataset = Path("artifacts/datasets/gqa_100k")
    info = json.loads((dataset / "provenance.json").read_text())
    annotation = dataset / "annotations/val_balanced_questions.json"
    source = json.loads(Path("artifacts/gqa_100k/selection.json").read_text())["sources"]["dev"]["sha256"]
    if file_hash(annotation) != source:
        raise ValueError("Unexpected validation source")
    qa = json.loads(annotation.read_text())
    pool = groups(qa, prior)
    print("Eligible images", len(pool), "questions", sum(map(len, pool.values())), flush=True)
    target.mkdir(parents=True, exist_ok=True)
    archive = RangeArchive(IMAGES)
    origins = info["images_archive"], info["images_transport"]
    mirror, members = mirror_archive(archive, None, "images.zip", cached_pair=origins)
    index = {Path(z.filename).stem: z for z in members if z.filename.endswith(".jpg")}

    def download(image):
        if not image.isascii() or not image.isalnum():
            raise ValueError("Unexpected image name")
        name = f"images/{image}.jpg"
        item = fetch_member(mirror, index[image], target / name)
        return image, name, item["sha256"]

    rows = []
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for i, (im, name, digest) in enumerate(executor.map(download, pool), 1):
                if digest in used:
                    continue
                used.add(digest)
                for qid in pool[im]:
                    q = qa[qid]
                    rows.append(
                        {
                            "dataset": "gqa",
                            "source_split": "val",
                            "image": name,
                            "image_id": im,
                            "image_sha256": digest,
                            "id": qid,
                            "question": q["question"],
                            "answer": q["answer"],
                            "types": q["types"],
                            "is_balanced": True,
                        }
                    )
                if i % 128 == 0:
                    print("prepared", i, "images", flush=True)
    finally:
        archive.close()
        mirror.close()
    tmp = target / "val.tmp"
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    audited = audit_manifests(prior=prior, extra=read_manifest(tmp, role="dev"))["extra"]
    final = target / "val.jsonl"
    if final.exists() and file_hash(final) != file_hash(tmp):
        raise ValueError("Refusing to replace different reserve")
    os.replace(tmp, final)
    report = {
        "prior_image_check_sha256": INDEPENDENT,
        "source_sha256": source,
        "plan_sha256": file_hash(PLAN),
        "manifest_sha256": file_hash(final),
        "questions": len(rows),
        "images": len(audited["image_ids"]),
        "id_order_sha256": object_hash([[r["id"], r["image_id"]] for r in rows]),
        "content_set_sha256": object_hash(audited["image_hashes"]),
        "disjoint": ["question_id", "image_id", "image_sha256"],
    }
    atomic_json(target / "selection.json", report)
    print("New assessment", report, flush=True)


def read_reserve(folder, digest):
    p = folder / "val.jsonl"
    info = json.loads((folder / "selection.json").read_text())
    if file_hash(p) != digest or digest != info["manifest_sha256"] or file_hash(PLAN) != info["plan_sha256"]:
        raise ValueError("Reserve or plan changed")
    data = read_manifest(p, role="dev")
    hashes = {r["image"]: r["image_sha256"] for r in data}
    if len(hashes) != info["images"] or len(data) != info["questions"] or any("boxes" in r for r in data):
        raise ValueError("Wrong evaluation split")
    if any(file_hash(k) != v for k, v in hashes.items()):
        raise ValueError("Reserve image changed")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--prior", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    prepare(args.target, args.prior, args.workers)
