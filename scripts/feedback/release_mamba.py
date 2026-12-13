"""Collect sanitized numerical records from the fixed-budget acceptance experiment."""

import hashlib
import json
from pathlib import Path

if __package__:
    from .release import write
else:
    from release import write

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "experiments/bimamba"
SOURCE = ROOT / "artifacts/bimamba"
TARGET = ROOT / "results/bimamba"


def copy(source, destination=None):
    write(destination or source, (SOURCE / source).read_bytes(), destination=TARGET)


def release():
    if (SOURCE / "protocol_before_training.md").read_bytes() != (CODE / "protocol.md").read_bytes():
        raise ValueError("The fixed plan changed")
    if (SOURCE / "probe_before_training.md").read_bytes() != (CODE / "probe_plan.md").read_bytes():
        raise ValueError("The probe changed")
    for name in ("selection", "official_wheel", "preflight", "reserve_inputs"):
        copy(name + ".json")
    modules = SOURCE / "packages/mamba_ssm"
    checks = {
        p.relative_to(modules).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(modules.rglob("*.py"))
        if p.parent != modules
    }
    if len(checks) != 20:
        raise ValueError("Missing official Mamba-2 Python/Triton sources")
    write("official_modules.json", (json.dumps(checks, indent=2) + "\n").encode(), destination=TARGET)
    for kind in ("mlp", "bimamba"):
        copy(kind + "/identity.json")
        copy(kind + "/updates.jsonl")
        for p in (SOURCE / kind).glob("session_*.json"):
            copy(p.relative_to(SOURCE))
    for split in ("dev", "reserve", "location"):
        copy(split + "/answers.csv")
        copy(split + "/summary.json")
    copy("dev/maps.json")
    for path in ("timings.csv", "summary.json", "verification.json"):
        copy("cost/" + path)
    for path in ("fit.csv", "summary.json", "ranking.csv"):
        copy("probe/" + path)
    copy("suite/acceptance.json", "acceptance.json")
    # Only the IDs, hashes and seeds are needed to connect evaluation to the
    # training order. Omit the raw questions, answers, boxes, and file paths.
    manifest = ROOT / "artifacts/feedback/data/train.jsonl"
    identities = []
    for s in manifest.read_text().splitlines()[:24000]:
        r = json.loads(s)
        identities.append([r["id"], r["image_id"]])
    info = {
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "questions": len(identities),
        "images": len({i for _, i in identities}),
    }
    write(
        "train_ids.csv",
        ("question_id,image_id\n" + "".join(f"{q},{i}\n" for q, i in identities)).encode(),
        destination=TARGET,
    )
    write("train.json", (json.dumps(info, indent=2) + "\n").encode(), destination=TARGET)
    print("Released", len(list(TARGET.rglob("*.*"))), "numerical files")


if __name__ == "__main__":
    release()
