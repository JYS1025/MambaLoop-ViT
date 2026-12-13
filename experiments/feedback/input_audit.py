"""Check all continuation examples and record only IDs, input sizes and mask availability."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from torch.utils.data import DataLoader
from transformers import AutoProcessor

from looped_vision.gqa_data import file_hash, object_hash
from looped_vision.trainer import read_checkpoint

from .data import DEFAULT, configuration, records
from .runtime import Questions


class Shapes(Questions):
    def __getitem__(self, index):
        item = super().__getitem__(index)
        profile = item["profile"]
        _, h, w = profile["image_grid_thw"][0]
        return {
            "question_id": item["id"],
            "sequence": profile["sequence_length"],
            "supervised": profile["supervised_tokens"],
            "patch_h": h,
            "patch_w": w,
            "question_length": len(item["question_ids"]),
            "usable_mask": int(item["target"] is not None),
        }


def run(cfg, output):
    if output.exists():
        raise FileExistsError(output)
    if file_hash(cfg["base_checkpoint"]) != cfg["base_sha256"]:
        raise ValueError("Base model changed")
    base = read_checkpoint(cfg["base_checkpoint"])["identity"]["config"]["training"]
    proc = AutoProcessor.from_pretrained(base["model_path"], local_files_only=True)
    rows = records(cfg, "train")[: cfg["examples"]]
    examples = Shapes(rows, proc, base, train=True)
    checked = list(DataLoader(examples, batch_size=None, num_workers=2))
    if [r["question_id"] for r in checked] != [r["id"] for r in rows]:
        raise ValueError("Unexpected input order")
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=checked[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(checked)
    print("Usable masks", sum(r["usable_mask"] for r in checked), "of", len(checked))
    print("Sequence counts", Counter(r["sequence"] for r in checked).most_common(21))
    print("Ordered question digest", object_hash([r["question_id"] for r in checked]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT)
    p.add_argument("--output", type=Path, default=Path("artifacts/feedback/input_sizes.csv"))
    options = p.parse_args()
    run(configuration(options.config), options.output)
