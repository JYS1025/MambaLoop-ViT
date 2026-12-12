#!/usr/bin/env python3
"""Download a pinned public Qwen checkpoint using the official Hub file API."""

import hashlib
import json
import subprocess
import urllib.request
from pathlib import Path

REPO = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
DESTINATION = Path("artifacts/checkpoints/Qwen3.5-2B")


def main():
    url = f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true"
    with urllib.request.urlopen(url, timeout=30) as response:
        metadata = json.load(response)
    assert metadata["sha"] == REVISION
    selected = [
        item
        for item in metadata["siblings"]
        if item["rfilename"].endswith((".json", ".jinja", ".safetensors"))
    ]
    selected.sort(key=lambda item: (item["rfilename"].endswith(".safetensors"), item["rfilename"]))
    provenance = {"repo": REPO, "revision": REVISION, "files": []}
    for item in selected:
        name = item["rfilename"]
        target = DESTINATION / name
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        if not target.exists() or target.stat().st_size != item["size"]:
            print("Downloading", name, item["size"], "bytes", flush=True)
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--silent",
                    "--show-error",
                    "--retry",
                    "2",
                    "--speed-limit",
                    "1024",
                    "--speed-time",
                    "30",
                    "--connect-timeout",
                    "30",
                    "--max-time",
                    "1800",
                    "--continue-at",
                    "-",
                    "--output",
                    str(partial),
                    f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}",
                ],
                check=True,
            )
            if partial.stat().st_size != item["size"]:
                raise RuntimeError(f"Size mismatch for {name}")
            partial.replace(target)
        with target.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        expected = item.get("lfs", {}).get("sha256")
        if expected and digest != expected:
            raise RuntimeError(f"SHA256 mismatch for {name}")
        provenance["files"].append({"file": name, "size": item["size"], "sha256": digest})
        print("Verified", name, flush=True)
    (DESTINATION / "research_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print("Pinned checkpoint ready:", DESTINATION, flush=True)


if __name__ == "__main__":
    main()
