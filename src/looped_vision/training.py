"""Answer-only loss that preserves gradients through a frozen VLM."""

import torch
from torch.nn import functional as F


def answer_token_loss(model, batch):
    labels = batch["labels"]
    inputs = {key: value for key, value in batch.items() if key != "labels"}
    outputs = model.model(**inputs, use_cache=False, return_dict=True)
    targets = labels[:, 1:]
    mask = targets.ne(-100)
    if not mask.any():
        raise ValueError("No supervised next-token positions")
    # Hidden position j predicts label j+1. Only the output head is sliced;
    # the complete language backbone remains in the gradient graph.
    selected_hidden = outputs.last_hidden_state[:, :-1][mask]
    logits = model.lm_head(selected_hidden)
    return F.cross_entropy(logits.float(), targets[mask])


def memory_snapshot(device):
    if device.type != "cuda":
        return {}
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    return {
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
        "current_free_gib": free / 2**30,
        "cuda_visible_total_gib": total / 2**30,
    }


def normalized_exact_match(prediction, target):
    # Only a smoke metric; real GQA/TextVQA use dataset-specific scoring.
    import re

    def norm(text):
        return " ".join(re.sub(r"[^\w\s]", "", text.lower()).split())

    return float(norm(prediction) == norm(target))
