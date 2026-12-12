"""GQA exact-answer accuracy, strict coverage, and paired image bootstrap.

The official GQA evaluator compares predicted == gold, then averages balanced
questions. We export whitespace-trimmed model strings without case folding,
punctuation stripping, synonym mapping, or answer-vocabulary guessing.
Source: https://github.com/dorarad/gqa/blob/master/evaluation/eval.py (lines 260–275).
This implements accuracy/type summaries, not the entire GQA metric suite.
"""

from collections import defaultdict

import numpy as np
import torch

from .gqa_data import make_loader
from .training import answer_token_loss


def score_predictions(records, predictions):
    if not records:
        raise ValueError("Cannot score an empty manifest")
    by_id = {}
    for prediction in predictions:
        qid = prediction["questionId"]
        if qid in by_id:
            raise ValueError(f"Duplicate prediction: {qid}")
        by_id[qid] = prediction
    if set(by_id) != {r["id"] for r in records}:
        raise ValueError("Prediction coverage must exactly match the manifest")
    grouped = {key: defaultdict(list) for key in ["structural", "semantic", "detailed"]}
    correct = []
    for record in records:
        item = by_id[record["id"]]
        prediction = item["prediction"]
        if not isinstance(prediction, str):
            raise TypeError("Prediction must be a string")
        value = float(prediction == record["answer"])
        correct.append(value)
        for key, groups in grouped.items():
            label = str(record.get("types", {}).get(key, "unknown"))
            groups[label].append((value, record["image_id"]))
    return {
        "accuracy": sum(correct) / len(correct),
        "questions": len(records),
        "images": len({r["image_id"] for r in records}),
        "coverage": 1.0,
        "scoring": "GQA exact string equality after generation whitespace trim",
        "by_type": {
            key: {
                label: {
                    "accuracy": sum(v for v, _ in values) / len(values),
                    "questions": len(values),
                    "images": len({i for _, i in values}),
                }
                for label, values in groups.items()
            }
            for key, groups in grouped.items()
        },
    }


def paired_image_bootstrap(records, predictions_a, predictions_b, *, repeats=2000, seed=42):
    score_predictions(records, predictions_a)
    score_predictions(records, predictions_b)
    a = {p["questionId"]: p["prediction"] for p in predictions_a}
    b = {p["questionId"]: p["prediction"] for p in predictions_b}
    grouped = defaultdict(list)
    for r in records:
        grouped[r["image_id"]].append(float(a[r["id"]] == r["answer"]) - float(b[r["id"]] == r["answer"]))
    totals = np.array([sum(grouped[k]) for k in sorted(grouped)])
    counts = np.array([len(grouped[k]) for k in sorted(grouped)])
    if repeats < 1:
        raise ValueError("Positive bootstrap repeats required")
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repeats):
        indices = rng.integers(0, len(totals), len(totals))
        values.append(float(totals[indices].sum() / counts[indices].sum()))
    return {
        "difference_a_minus_b": float(totals.sum() / counts.sum()),
        "ci95": np.quantile(values, [0.025, 0.975]).tolist(),
        "images": len(totals),
        "questions": int(counts.sum()),
        "repeats": repeats,
        "seed": seed,
        "interpretation": "Evaluation-image uncertainty conditional on these checkpoints; not training-seed variance",
    }


def _device_batch(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def evaluate(model, processor, dataset, config, device, *, generate=True, limit=None):
    """Fail on missing predictions; always restore the caller's train/eval mode."""
    previous_mode = model.training
    model.eval()
    losses, predictions = [], []
    loader = make_loader(dataset, config, shuffle=False)
    iterator = iter(loader)
    try:
        with (
            torch.inference_mode(),
            torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
        ):
            count = len(dataset) if limit is None else min(limit, len(dataset))
            for _ in range(count):
                item = next(iterator)
                full = _device_batch(item["full"], device)
                loss = answer_token_loss(model, full)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite evaluation loss")
                losses.append(float(loss))
                del full, loss
                if generate:
                    prompt = _device_batch(item["prompt"], device)
                    output = model.generate(
                        **prompt, do_sample=False, max_new_tokens=config["max_new_tokens"], use_cache=True
                    )
                    ids = output[0, prompt["input_ids"].shape[1] :].tolist()
                    raw = processor.tokenizer.decode(ids, skip_special_tokens=True)
                    predictions.append(
                        {
                            "questionId": item["id"],
                            "prediction": raw.strip(),
                            "raw_prediction": raw,
                            "generated_tokens": len(ids),
                            "hit_generation_cap": len(ids) == config["max_new_tokens"]
                            and ids[-1] != processor.tokenizer.eos_token_id,
                        }
                    )
                    del prompt, output
    finally:
        del iterator, loader
        model.train(previous_mode)
    metrics = {"answer_nll": sum(losses) / len(losses), "questions": len(losses)}
    if generate:
        metrics.update(score_predictions(dataset.records[: len(losses)], predictions))
    return metrics, predictions
