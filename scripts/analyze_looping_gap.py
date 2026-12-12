"""Read-only paired analysis of completed K=1/K=3 GQA runs."""
import json
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/looping_gap"
OUT.mkdir(parents=True, exist_ok=True)
RUNS = {
    "k1": ROOT / "artifacts/runs/gqa_k1_100k_seed42",
    "k3": ROOT / "artifacts/runs/gqa_naive_100k_seed42",
}
records = [json.loads(s) for s in (ROOT / "artifacts/gqa_100k/final.jsonl").read_text().splitlines()]
final = {k: json.loads((p / "final.json").read_text()) for k, p in RUNS.items()}
pred = {k: {r["questionId"]: r for r in v["predictions"]} for k, v in final.items()}
assert all(set(v) == {r["id"] for r in records} for v in pred.values())
groups = {k: defaultdict(list) for k in ["structural", "semantic", "detailed", "answer_words"]}
contingency = Counter()
examples = defaultdict(list)
for r in records:
    a, b = [pred[k][r["id"]]["prediction"] for k in ["k1", "k3"]]
    x, y = a == r["answer"], b == r["answer"]
    tag = "both_correct" if x and y else "k1_only" if x else "k3_only" if y else "both_wrong"
    contingency[tag] += 1
    if len(examples[tag]) < 30:
        examples[tag].append({"id": r["id"], "image_id": r["image_id"], "question": r["question"],
                              "answer": r["answer"], "k1": a, "k3": b, "types": r["types"]})
    for family in ["structural", "semantic", "detailed"]:
        groups[family][r["types"].get(family, "unknown")].append((x, y))
    groups["answer_words"][str(min(len(r["answer"].split()), 3))].append((x, y))
group_stats = {
    family: {label: {"n": len(v), "k1": st.mean(x for x, y in v), "k3": st.mean(y for x, y in v),
                     "k1_minus_k3_pp": 100 * st.mean(int(x)-int(y) for x,y in v),
                     "net_questions": sum(int(x)-int(y) for x,y in v)}
             for label, v in sorted(d.items(), key=lambda kv: -len(kv[1]))}
    for family, d in groups.items()
}
normalize = lambda s: re.sub(r"[^\w\s]", "", s.lower()).strip()
formatting = {}
for k, pp in pred.items():
    formatting[k] = {
        "generation_cap": sum(p["hit_generation_cap"] for p in pp.values()),
        "empty": sum(not p["prediction"] for p in pp.values()),
        "mean_generated_tokens": st.mean(p["generated_tokens"] for p in pp.values()),
        "mean_answer_words": st.mean(len(p["prediction"].split()) for p in pp.values()),
        "case_punctuation_only_rescues": sum(
            pp[r["id"]]["prediction"] != r["answer"] and
            normalize(pp[r["id"]]["prediction"]) == normalize(r["answer"]) for r in records),
    }
training = {}
rows = {}
for k, p in RUNS.items():
    case = "P0" if k == "k1" else "P1"
    rows[k] = [json.loads(s) for s in (p / case / "training.jsonl").read_text().splitlines()]
    training[k] = {}
    for lo, hi in [(0, 1250), (1250, 3750), (3750, 6250), (6250, 12500), (11500, 12500)]:
        rr = [r for r in rows[k] if lo < r["step"] <= hi]
        gg = [r["gradient_norm_before_clip"] for r in rr]
        training[k][f"updates_{lo+1}_{hi}"] = {
            "n": len(rr), "answer_nll": st.mean(r["answer_nll"] for r in rr),
            "grad_norm_mean": st.mean(gg), "grad_norm_median": st.median(gg),
            "clip_fraction": st.mean(g > 1 for g in gg), "seconds_mean": st.mean(r["seconds"] for r in rr),
        }
assert len(rows["k1"]) == len(rows["k3"]) == 12500
matched = {
    "steps": all(a["step"] == b["step"] for a,b in zip(*rows.values())),
    "sample_ids_order": all(a["sample_ids"] == b["sample_ids"] for a,b in zip(*rows.values())),
    "input_profiles": all(a["input_profiles"] == b["input_profiles"] for a,b in zip(*rows.values())),
    "learning_rates": all(a["learning_rates"] == b["learning_rates"] for a,b in zip(*rows.values())),
}
profile = [p for r in rows["k1"] for p in r["input_profiles"]]
supervised = Counter(p["supervised_tokens"] for p in profile)
pilot = json.loads((ROOT / "artifacts/runs/gqa_pilot_seed42/results.json").read_text())["rows"]
result = {
    "scope": "Descriptive post-hoc analysis; no new training or altered final scoring",
    "final": {k:v["metrics"] for k,v in final.items()}, "paired": dict(contingency),
    "group_stats": group_stats, "formatting": formatting, "training": training,
    "matched": matched, "supervised_tokens_including_eos": dict(supervised),
    "supervised_tokens_mean": st.mean(p["supervised_tokens"] for p in profile),
    "visual_patches_mean": st.mean(p["image_grid_thw"][0][1]*p["image_grid_thw"][0][2] for p in profile),
    "pilot": pilot, "examples": dict(examples),
}
(OUT / "saved_results_analysis.json").write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n")
print(json.dumps({k: result[k] for k in ["paired", "formatting", "training", "matched", "supervised_tokens_mean"]}, indent=2))
print(json.dumps({k:group_stats[k] for k in ["structural", "semantic"]}, indent=2))
