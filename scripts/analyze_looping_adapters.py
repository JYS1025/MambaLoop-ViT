"""CPU-only adapter magnitude and image-clustered subgroup uncertainty."""
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/looping_gap"
torch.set_num_threads(2)
records = [json.loads(s) for s in (ROOT / "artifacts/gqa_100k/final.jsonl").read_text().splitlines()]
runs = {"k1":("gqa_k1_100k_seed42","P0"), "k3":("gqa_naive_100k_seed42","P1")}
predictions, adapters = {}, {}
for label, (run,case) in runs.items():
    path = ROOT / "artifacts/runs" / run
    predictions[label] = {p["questionId"]:p["prediction"] for p in json.loads((path/"final.json").read_text())["predictions"]}
    adapters[label] = torch.load(path/case/"checkpoints/best.pt",map_location="cpu",weights_only=True)["parameters"]

rows = []
with safe_open(ROOT/"artifacts/checkpoints/Qwen3.5-2B/model.safetensors-00001-of-00001.safetensors",framework="pt",device="cpu") as weights:
    for block in range(12,16):
        for projection in ["qkv","proj"]:
            prefix = f"vision.blocks.{block}.attn.{projection}"
            weight = weights.get_tensor(f"model.visual.blocks.{block}.attn.{projection}.weight").float()
            deltas = {}
            for label, params in adapters.items():
                a,b = [params[f"{prefix}.lora_{name}.default.weight"] for name in ["A","B"]]
                deltas[label] = (b @ a) * 2.0
            rows.append({"block":block,"projection":projection,
                         **{f"{label}_relative_delta_frobenius":float(delta.norm()/weight.norm()) for label,delta in deltas.items()},
                         "delta_direction_cosine_k1_k3": float(torch.nn.functional.cosine_similarity(deltas["k1"].flatten()[None],deltas["k3"].flatten()[None]))})

subgroups = {}
for family in ["structural","semantic"]:
    for label in sorted({r["types"][family] for r in records}):
        chosen = [r for r in records if r["types"][family] == label]
        images = sorted({r["image_id"] for r in chosen})
        sums = np.array([sum(int(predictions["k1"][r["id"]]==r["answer"])-int(predictions["k3"][r["id"]]==r["answer"]) for r in chosen if r["image_id"]==image) for image in images])
        counts = np.array([sum(r["image_id"]==image for r in chosen) for image in images])
        indices = np.random.default_rng(42).integers(0,len(images),(2000,len(images)))
        differences = sums[indices].sum(1)/counts[indices].sum(1)
        subgroups[f"{family}:{label}"]={"n":len(chosen),"images":len(images),"k1_minus_k3":float(sums.sum()/counts.sum()),
                                          "ci95":np.quantile(differences,[0.025,0.975]).tolist(),
                                          "warning":"Exploratory subgroup; no multiple-comparison correction; conditional on checkpoints"}
result={"adapter_magnitudes":rows,"exploratory_image_bootstrap":subgroups}
(OUT/"adapters_and_subgroups.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
