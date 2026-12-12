#!/usr/bin/env python3
"""Fetch official balanced GQA annotations and selected original ZIP images.

HTTP byte ranges avoid downloading the entire 21.8GB image archive. Every
extracted member is checked against its ZIP CRC/size and recorded with SHA256.
Only the selected balanced annotations/images are retained; no model features.
"""

import argparse
import hashlib
import io
import json
import os
import re
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

try:
    import httpx
except ModuleNotFoundError:
    import httpx2 as httpx  # Name used by the pinned huggingface_hub environment.

from looped_vision.gqa_data import audit_manifests, file_hash, prepare_gqa, read_manifest
from looped_vision.trainer import atomic_json

LANDING = "https://cs.stanford.edu/people/dorarad/gqa/download.html"
QUESTIONS = "https://downloads.cs.stanford.edu/nlp/data/gqa/questions1.2.zip"
IMAGES = "https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip"
MIRROR_REVISION = "72af8107904517f819df370a46a9c73bdac8a2ba"
MIRROR = f"https://huggingface.co/datasets/zrchen03/llava_eval/resolve/{MIRROR_REVISION}/gqa"


class RangeArchive(io.RawIOBase):
    """Seekable read-only remote ZIP with strict response/range identity checks."""

    def __init__(self, url, *, retries=5):
        super().__init__()
        self.url, self.retries, self.position = url, retries, 0
        self.download_url = url
        self.client = httpx.Client(
            follow_redirects=True,
            timeout=60,
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=16),
        )
        self.size = self.etag = self.modified = None
        _, headers = self._request(0, 0)
        self.size = int(headers["Content-Range"].rsplit("/", 1)[1])
        self.etag, self.modified = headers.get("ETag"), headers.get("Last-Modified")

    @property
    def identity(self):
        return {"url": self.url, "size": self.size, "etag": self.etag, "last_modified": self.modified}

    def _request(self, start, end):
        headers = {
            "Range": f"bytes={start}-{end}",
            "Accept-Encoding": "identity",
            "User-Agent": "GQA-research-fetch/1.0",
        }
        if self.etag:
            headers["If-Match"] = self.etag
        for attempt in range(self.retries):
            try:
                with self.client.stream("GET", self.download_url, headers=headers) as response:
                    if response.status_code == 403 and self.download_url != self.url:
                        self.download_url = self.url
                        raise OSError("Refreshing expired public CDN redirect")
                    if response.status_code in {408, 429, 500, 502, 503, 504}:
                        if response.status_code == 429:
                            time.sleep(float(response.headers.get("Retry-After", "10")))
                        raise OSError(f"Temporary HTTP {response.status_code}")
                    if response.status_code != 206:
                        raise ValueError(f"Server must honor byte ranges, got {response.status_code}")
                    match = re.fullmatch(
                        r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
                    )
                    if not match or (int(match[1]), int(match[2])) != (start, end):
                        raise ValueError("Incorrect HTTP Content-Range")
                    if self.size is not None and int(match[3]) != self.size:
                        raise ValueError("Archive size changed during download")
                    if self.etag and response.headers.get("ETag") != self.etag:
                        raise ValueError("Archive ETag changed during download")
                    self.download_url = str(response.url)
                    data = response.read()
                    if len(data) != end - start + 1:
                        raise OSError("Incomplete byte-range download")
                    return data, response.headers
            except (OSError, httpx.HTTPError):
                if attempt + 1 == self.retries:
                    raise
                time.sleep(min(8, 0.5 * 2**attempt))

    def fetch(self, start, length):
        if length < 0 or start < 0 or start + length > self.size:
            raise ValueError("Range outside archive")
        if length > 2 * 1024 * 1024:
            # Keep large annotation/central-index transfers bounded per request.
            # Only this branch parallelizes; individual image jobs share the
            # caller's worker pool and do not create nested pools.
            chunk = 1024 * 1024
            ranges = [(i, min(start + length, i + chunk) - 1) for i in range(start, start + length, chunk)]
            workers = 3 if "downloads.cs.stanford.edu" in self.url else 8
            with ThreadPoolExecutor(max_workers=workers) as pool:
                parts = list(pool.map(lambda pair: self._request(*pair)[0], ranges))
            return b"".join(parts)
        return self._request(start, start + length - 1)[0] if length else b""

    def seekable(self):
        return True

    def close(self):
        if hasattr(self, "client"):
            self.client.close()
        super().close()

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        if whence not in {os.SEEK_SET, os.SEEK_CUR, os.SEEK_END}:
            raise ValueError("Invalid seek mode")
        position = offset + {os.SEEK_SET: 0, os.SEEK_CUR: self.position, os.SEEK_END: self.size}[whence]
        if position < 0:
            raise ValueError("Negative seek")
        self.position = position
        return position

    def read(self, size=-1):
        length = self.size - self.position if size < 0 else min(size, max(0, self.size - self.position))
        result = self.fetch(self.position, length)
        self.position += length
        return result


def member_record(info, digest):
    return {
        "archive_member": info.filename,
        "size": info.file_size,
        "compressed_size": info.compress_size,
        "crc32": f"{info.CRC:08x}",
        "sha256": digest,
    }


def fetch_member(archive, info, destination):
    """One range per typical image; stream inflation and validate before rename."""
    destination = Path(destination)
    if (
        info.is_dir()
        or info.flag_bits & 1
        or info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
    ):
        raise ValueError("Unsupported ZIP member")
    if ".." in PurePosixPath(info.filename).parts or PurePosixPath(info.filename).is_absolute():
        raise ValueError("Unsafe ZIP member path")
    if destination.exists() and destination.stat().st_size == info.file_size:
        crc, digest = 0, hashlib.sha256()
        with destination.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                crc = zlib.crc32(chunk, crc)
                digest.update(chunk)
        if crc == info.CRC:
            return member_record(info, digest.hexdigest())
        raise ValueError(f"Existing file CRC mismatch: {destination}")
    # Local extra fields can differ from central-directory fields. The common
    # case fits this allowance; fetch the remaining bytes if a larger one occurs.
    filename = info.filename.encode("utf-8" if info.flag_bits & 0x800 else "cp437")
    length = min(
        archive.size - info.header_offset, 30 + len(filename) + len(info.extra) + 64 + info.compress_size
    )
    data = archive.fetch(info.header_offset, length)
    if data[:4] != b"PK\x03\x04":
        raise ValueError("Invalid ZIP local header")
    name_length, extra_length = struct.unpack_from("<HH", data, 26)
    offset = 30 + name_length + extra_length
    if data[30 : 30 + name_length] != filename or struct.unpack_from("<H", data, 8)[0] != info.compress_type:
        raise ValueError("Local header differs from central ZIP index")
    needed = offset + info.compress_size
    if needed > len(data):
        data += archive.fetch(info.header_offset + len(data), needed - len(data))
    payload = memoryview(data)[offset:needed]
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    crc, total, digest = 0, 0, hashlib.sha256()
    decoder = zlib.decompressobj(-zlib.MAX_WBITS) if info.compress_type == zipfile.ZIP_DEFLATED else None
    with temporary.open("wb") as stream:
        for start in range(0, len(payload), 1024 * 1024):
            compressed = payload[start : start + 1024 * 1024]
            chunk = decoder.decompress(compressed) if decoder else compressed
            total += len(chunk)
            if total > info.file_size:
                raise ValueError("Expanded ZIP member exceeds declared size")
            crc = zlib.crc32(chunk, crc)
            digest.update(chunk)
            stream.write(chunk)
        if decoder and (not decoder.eof or decoder.unused_data or decoder.unconsumed_tail):
            raise ValueError("Incomplete/extra ZIP deflate stream")
    if total != info.file_size or crc != info.CRC:
        raise ValueError(f"ZIP member size/CRC mismatch: {info.filename}")
    os.replace(temporary, destination)
    return member_record(info, digest.hexdigest())


def open_questions():
    try:
        return RangeArchive(QUESTIONS, retries=2)
    except (OSError, httpx.HTTPError):
        # The official archive currently returns HTTPS 503 while the same
        # public Stanford endpoint serves the archive over HTTP. No credentials.
        print("Official question HTTPS endpoint unavailable; using its HTTP endpoint", flush=True)
        return RangeArchive(QUESTIONS.replace("https:", "http:", 1))


def mirror_archive(original, infos, name, cached_pair=None):
    mirror = RangeArchive(f"{MIRROR}/{name}")
    with zipfile.ZipFile(mirror) as index:
        mirrored = index.infolist()
    if cached_pair == (original.identity, mirror.identity):
        print(
            "Reusing full index verification: official and mirror archive identities unchanged:",
            name,
            flush=True,
        )
        return mirror, mirrored
    if infos is None:
        with zipfile.ZipFile(original) as index:
            infos = index.infolist()
    signature = lambda entries: {i.filename: (i.file_size, i.CRC) for i in entries}
    if signature(infos) != signature(mirrored):
        raise ValueError("Mirror file list/size/CRC differs from the official archive")
    print("Verified full mirror member index against official archive:", name, flush=True)
    return mirror, mirrored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/datasets/gqa"))
    parser.add_argument("--manifests", type=Path, default=Path("artifacts/gqa_pilot"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--mirror", action="store_true", help="Use a pinned mirror after official ZIP index verification"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-size", type=int, default=10000)
    parser.add_argument("--dev-size", type=int, default=1000)
    parser.add_argument("--test-size", type=int, default=2000)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error("Use 1–16 download workers")
    root, manifests = args.output.resolve(), args.manifests.resolve()
    root.mkdir(parents=True, exist_ok=True)
    previous_path = root / "provenance.json"
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else {}
    annotations = root / "annotations"
    provenance = {
        "landing_page": LANDING,
        "landing_page_license_link": "https://creativecommons.org/licenses/by/4.0/",
        "fetched_at": datetime.now(UTC).isoformat(),
        "verification": "ZIP entry size/CRC32 plus recorded extracted-file SHA256; no publisher SHA256 provided",
    }
    questions = open_questions()
    provenance["questions_archive"] = questions.identity
    with zipfile.ZipFile(questions) as index:
        infos = index.infolist()
    if args.mirror:
        questions, infos = mirror_archive(questions, infos, "questions1.2.zip")
        provenance["questions_transport"] = questions.identity
        provenance["mirror_revision"] = MIRROR_REVISION
        provenance["mirror_validation"] = "Full member filename/size/CRC index matches official archive"
    print("Question archive members:", [i.filename for i in infos if not i.is_dir()], flush=True)
    names = [
        "train_balanced_questions.json",
        "val_balanced_questions.json",
        "testdev_balanced_questions.json",
    ]
    provenance["annotations"] = {}
    for name in names:
        matches = [i for i in infos if PurePosixPath(i.filename).name == name]
        if len(matches) != 1:
            raise ValueError(f"Expected one official archive entry: {name}")
        print("Fetching annotation", name, matches[0].file_size, flush=True)
        provenance["annotations"][name] = fetch_member(questions, matches[0], annotations / name)
        atomic_json(root / "provenance.json", provenance)
    selection_path = manifests / "selection.json"
    sizes = {"train": args.train_size, "dev": args.dev_size, "final": args.test_size}
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
        if selection["seed"] != args.seed or any(
            selection["sources"][s]["selected"] != n for s, n in sizes.items()
        ):
            raise ValueError("Existing selection differs; use a fresh manifest directory")
        for role, name in zip(["train", "dev", "final"], names):
            if selection["sources"][role]["sha256"] != provenance["annotations"][name]["sha256"]:
                raise ValueError("Existing selection annotation source changed")
    else:
        prepare_gqa(
            SimpleNamespace(
                train_questions=annotations / names[0],
                dev_questions=annotations / names[1],
                test_questions=annotations / names[2],
                images=root / "images",
                output=manifests,
                train_size=args.train_size,
                dev_size=args.dev_size,
                test_size=args.test_size,
                seed=args.seed,
                plan_only=True,
            )
        )
    selected = {
        s: [json.loads(line) for line in (manifests / f"{s}.jsonl").read_text().splitlines()] for s in sizes
    }
    needed = {r["image_id"] for rows in selected.values() for r in rows}
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", i) for i in needed):
        raise ValueError("Unsafe image ID")
    images = RangeArchive(IMAGES)
    provenance["images_archive"] = images.identity
    if args.mirror:
        cached_pair = None
        if previous.get("mirror_revision") == MIRROR_REVISION and previous.get("mirror_validation") == (
            "Full member filename/size/CRC index matches official archive"
        ):
            cached_pair = (previous.get("images_archive"), previous.get("images_transport"))
        images, image_infos = mirror_archive(images, None, "images.zip", cached_pair)
        provenance["images_transport"] = images.identity
    else:
        with zipfile.ZipFile(images) as index:
            image_infos = index.infolist()
    all_images = {PurePosixPath(i.filename).stem: i for i in image_infos if i.filename.endswith(".jpg")}
    if needed - all_images.keys():
        raise ValueError(f"Images missing from official archive: {sorted(needed - all_images.keys())[:10]}")
    provenance["selected_images"] = len(needed)
    atomic_json(root / "provenance.json", provenance)
    print(
        "Fetching",
        len(needed),
        "selected images; compressed bytes",
        sum(all_images[i].compress_size for i in needed),
        flush=True,
    )
    records = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(fetch_member, images, all_images[i], root / "images" / f"{i}.jpg"): i
            for i in sorted(needed)
        }
        for future in as_completed(futures):
            image_id = futures[future]
            records[image_id] = future.result()
            if len(records) % 100 == 0 or len(records) == len(needed):
                print("Images verified", len(records), "/", len(needed), flush=True)
    atomic_json(root / "image_checksums.json", records)
    from PIL import Image

    for image_id in sorted(needed):
        with Image.open(root / "images" / f"{image_id}.jpg") as image:
            image.verify()
    for role, rows in selected.items():
        for row in rows:
            row["image_sha256"] = records[row["image_id"]]["sha256"]
        target = manifests / f"{role}.jsonl"
        temporary = target.with_suffix(".jsonl.tmp")
        temporary.write_text("".join(json.dumps(r) + "\n" for r in rows))
        os.replace(temporary, target)
    splits = {
        s: read_manifest(manifests / f"{s}.jsonl", role={"final": "final", "dev": "dev", "train": "train"}[s])
        for s in sizes
    }
    audit = audit_manifests(**splits)
    atomic_json(manifests / "split_audit.json", audit)
    selection = json.loads(selection_path.read_text())
    selection.setdefault("initial_plan_only", selection["plan_only"])
    selection.update(plan_only=False, verified_images=len(needed))
    atomic_json(selection_path, selection)
    provenance.update(
        selected_split_sizes=sizes,
        extracted_image_bytes=sum(r["size"] for r in records.values()),
        image_checksums_sha256=file_hash(root / "image_checksums.json"),
        selection_sha256=file_hash(selection_path),
        manifests_sha256={s: file_hash(manifests / f"{s}.jsonl") for s in sizes},
        pil_verify="passed for every selected image",
        completed_at=datetime.now(UTC).isoformat(),
    )
    atomic_json(root / "provenance.json", provenance)
    print(
        "GQA ready:",
        {s: {k: v for k, v in a.items() if not isinstance(v, list)} for s, a in audit.items()},
        flush=True,
    )


if __name__ == "__main__":
    main()
