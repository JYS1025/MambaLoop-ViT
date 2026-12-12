"""Audited execution-only optimizations; the locked research package stays intact.

Training keeps microbatch=1 and the identical optimizer/sample schedule. Only
activation recomputation can be disabled, after a real-model gradient check.
Evaluation preserves per-question (rather than token-weighted) mean NLL.
"""

import hashlib
import json
import math
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from looped_vision.evaluation import score_predictions
from looped_vision.gqa_data import EpochOrder

ROOT = Path(__file__).resolve().parents[1]
SEQUENCE_KEYS = {"input_ids", "attention_mask", "labels", "token_type_ids", "mm_token_type_ids"}
IMAGE_KEYS = {"pixel_values", "image_grid_thw"}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_plan(path):
    plan = json.loads(Path(path).read_text())
    if plan.get("format_version") != 1 or not plan.get("validated"):
        raise ValueError("A completed real-model validation plan is required")
    for name, expected in plan["implementation_sha256"].items():
        if digest(name) != expected:
            raise ValueError(f"Optimization implementation changed after validation: {name}")
    if digest(plan["benchmark"]) != plan["benchmark_sha256"]:
        raise ValueError("Optimization validation evidence changed")
    return plan


def collate_visual(items, *, kind, pad_token_id, padding_side="left"):
    """Left-pad text, concatenate patches, retain one separate grid per image."""
    if not items or kind not in {"full", "prompt"}:
        raise ValueError("A nonempty single-image batch is required")
    if padding_side not in {"left", "right"}:
        raise ValueError("Padding side must be left or right")
    examples = [item[kind] for item in items]
    keys = set(examples[0])
    if kind == "prompt" and "labels" in keys:
        raise ValueError("Generation inputs must not contain answer labels")
    if keys - SEQUENCE_KEYS - IMAGE_KEYS or any(set(example) != keys for example in examples):
        raise ValueError("Unsupported or inconsistent processor fields")
    width = max(example["input_ids"].shape[1] for example in examples)
    for example in examples:
        if example["input_ids"].shape[0] != 1 or example["image_grid_thw"].shape != (1, 3):
            raise ValueError("Each example must contain exactly one still image")
        if int(example["image_grid_thw"][0, 0]) != 1:
            raise ValueError("Video is outside the validated optimization scope")
    batch = {}
    for key in keys:
        if key in IMAGE_KEYS:
            batch[key] = torch.cat([example[key] for example in examples], dim=0)
        else:
            value = -100 if key == "labels" else pad_token_id if key == "input_ids" else 0
            batch[key] = torch.cat(
                [
                    F.pad(
                        example[key],
                        (width - example[key].shape[1], 0)
                        if padding_side == "left"
                        else (0, width - example[key].shape[1]),
                        value=value,
                    )
                    for example in examples
                ]
            )
    return batch


def question_losses(model, batch):
    """Match the original mean-token CE separately for each question."""
    labels = batch["labels"]
    inputs = {key: value for key, value in batch.items() if key != "labels"}
    outputs = model.model(**inputs, use_cache=False, return_dict=True)
    targets = labels[:, 1:]
    mask = targets.ne(-100)
    if not mask.any(dim=1).all():
        raise ValueError("Every question needs at least one supervised answer token")
    hidden = outputs.last_hidden_state[:, :-1][mask]
    logits = model.lm_head(hidden)
    token_losses = F.cross_entropy(logits.float(), targets[mask], reduction="none")
    rows = mask.nonzero(as_tuple=False)[:, 0]
    return torch.stack([token_losses[rows.eq(index)].mean() for index in range(labels.shape[0])])


def checkpoint_policy(model, wrapper, enabled):
    wrapper.spec = replace(wrapper.spec, checkpoint_vision=enabled)
    if enabled:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_disable()


def evaluate_batched(
    model,
    processor,
    dataset,
    config,
    device,
    *,
    generate=True,
    limit=None,
    batch_size=4,
    greedy_margin=0.5,
):
    """Preserve order/coverage, using single-example decode near greedy ties.

    A numerical canary is required before production use. Low-margin batched
    predictions are rerun with the original single-example decode path.
    """
    if batch_size < 1:
        raise ValueError("Positive evaluation batch size required")
    previous_mode = model.training
    model.eval()
    losses, predictions, fallbacks = [], [], 0
    count = len(dataset) if limit is None else min(limit, len(dataset))
    workers = config["num_workers"]
    options = {"prefetch_factor": 2, "multiprocessing_context": "spawn"} if workers else {}
    loader = DataLoader(
        Subset(dataset, range(count)),
        batch_size=batch_size,
        collate_fn=list,
        sampler=EpochOrder(count, config["seed"], shuffle=False),
        num_workers=workers,
        pin_memory=config.get("pin_memory", True),
        generator=torch.Generator().manual_seed(config["seed"]),
        **options,
    )
    iterator = iter(loader)
    pad = processor.tokenizer.pad_token_id
    if pad is None:
        raise ValueError("Explicit tokenizer pad token required")
    try:
        with (
            torch.inference_mode(),
            torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
        ):
            for items in iterator:
                full = {
                    k: v.to(device, non_blocking=True)
                    for k, v in collate_visual(items, kind="full", pad_token_id=pad).items()
                }
                values = question_losses(model, full)
                if not torch.isfinite(values).all():
                    raise FloatingPointError("Non-finite evaluation loss")
                losses.extend(values.float().cpu().tolist())
                del full, values
                if not generate:
                    continue
                prompt = {
                    k: v.to(device, non_blocking=True)
                    for k, v in collate_visual(items, kind="prompt", pad_token_id=pad).items()
                }
                width = prompt["input_ids"].shape[1]
                output = model.generate(
                    **prompt,
                    do_sample=False,
                    max_new_tokens=config["max_new_tokens"],
                    use_cache=True,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
                generated = output.sequences[:, width:]
                ambiguous = torch.zeros(len(items), dtype=torch.bool, device=device)
                alive = torch.ones_like(ambiguous)
                eos = model.generation_config.eos_token_id
                eos = [eos] if isinstance(eos, int) else list(eos)
                for step, scores in enumerate(output.scores):
                    top = scores.float().topk(2, dim=-1).values
                    ambiguous |= alive & (top[:, 0] - top[:, 1] < greedy_margin)
                    ended = torch.zeros_like(alive)
                    for token in eos:
                        ended |= generated[:, step].eq(token)
                    alive &= ~ended
                ambiguous = ambiguous.cpu().tolist()
                sequences = generated.cpu().tolist()
                del output, generated, prompt
                for item, ids, rerun in zip(items, sequences, ambiguous, strict=True):
                    if rerun and batch_size > 1:
                        prompt_one = {k: v.to(device, non_blocking=True) for k, v in item["prompt"].items()}
                        single = model.generate(
                            **prompt_one,
                            do_sample=False,
                            max_new_tokens=config["max_new_tokens"],
                            use_cache=True,
                        )
                        ids = single[0, prompt_one["input_ids"].shape[1] :].cpu().tolist()
                        del prompt_one, single
                        fallbacks += 1
                    for index, token in enumerate(ids):
                        if token in eos:
                            ids = ids[: index + 1]
                            break
                    raw = processor.tokenizer.decode(ids, skip_special_tokens=True)
                    predictions.append(
                        {
                            "questionId": item["id"],
                            "prediction": raw.strip(),
                            "raw_prediction": raw,
                            "generated_tokens": len(ids),
                            "hit_generation_cap": len(ids) == config["max_new_tokens"] and ids[-1] not in eos,
                        }
                    )
    finally:
        del iterator, loader
        model.train(previous_mode)
    if len(losses) != count or any(not math.isfinite(value) for value in losses):
        raise ValueError("Incomplete or non-finite evaluation")
    metrics = {"answer_nll": sum(losses) / count, "questions": count}
    if generate:
        metrics.update(score_predictions(dataset.records[:count], predictions))
    metrics["execution"] = {
        "batch_size": batch_size,
        "greedy_margin": greedy_margin,
        "single_example_greedy_fallbacks": fallbacks,
        "nll_reduction": "mean of per-question mean answer-token cross entropy",
    }
    return metrics, predictions


def install(plan, case):
    """Install explicit process-local wrappers, never edit the frozen package."""
    from looped_vision import train_vqa

    original_runtime = train_vqa.runtime

    @contextmanager
    def optimized_runtime(config, selected_case):
        with original_runtime(config, selected_case) as values:
            model, wrapper, _parameters, _metadata = values
            if plan["disable_training_checkpointing"]:
                checkpoint_policy(model, wrapper, False)
            yield values

    train_vqa.runtime = optimized_runtime
    if plan["evaluation_batch_size"] > 1:

        def optimized_evaluate(*args, **kwargs):
            return evaluate_batched(
                *args,
                **kwargs,
                batch_size=plan["evaluation_batch_size"],
                greedy_margin=plan["greedy_margin"],
            )

        train_vqa.evaluate = optimized_evaluate
    return train_vqa
