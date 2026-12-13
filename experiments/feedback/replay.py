"""Exact-shape replay for the frozen decoder. Never pads, batches or reorders samples.

Each sequence length owns its own CUDA graph pool. Only the frozen language
backbone is captured. Native multimodal position IDs, the answer loss and the
gradient to each visual embedding are checked against ordinary Transformers.
"""

import time

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3_5.modeling_qwen3_5 import create_causal_mask, create_recurrent_attention_mask

from .runtime import loss


def prompt_state(model, batch):
    core = model.model
    ids = batch["input_ids"]
    if len(ids) != 1 or not batch["attention_mask"].all().item():
        raise ValueError("Only one unpadded sequence can use exact replay")
    token = core.get_input_embeddings()(ids)
    mask, _ = core.get_placeholder_mask(ids, inputs_embeds=token, image_features=None)
    pos = core.compute_3d_position_ids(
        input_ids=ids,
        inputs_embeds=token,
        image_grid_thw=batch["image_grid_thw"],
        attention_mask=batch["attention_mask"],
        mm_token_type_ids=batch["mm_token_type_ids"],
    )
    if pos.shape != (3, 1, ids.shape[1]) or token.dtype != torch.bfloat16:
        raise ValueError("Unexpected Qwen3.5 decoder interface")
    args = {
        "config": core.language_model.config,
        "inputs_embeds": token,
        "attention_mask": batch["attention_mask"],
        "past_key_values": None,
        "position_ids": None,
    }
    masks = {
        "full_attention": create_causal_mask(**args),
        "linear_attention": create_recurrent_attention_mask(**args),
    }
    if any(z is not None for z in masks.values()):
        raise ValueError("Cannot replay masked sequences")
    return token, mask, pos


def task_loss(model, batch, hidden):
    labels = batch["labels"][:, 1:]
    score = labels.ne(-100)
    logits = model.lm_head(hidden[:, :-1][score])
    return F.cross_entropy(logits.float(), labels[score])


def checkpointed_decoder(lm, hidden, positions):
    """Run the pinned unpadded Qwen decoder, rematerializing each layer during backward.

    Capture order and the BF16 autocast scope match the eager model. The frozen,
    deterministic decoder is in eval mode and receives three position channels.
    """
    if lm.training or positions.shape[0] != 3 or len(lm.layers) != lm.config.num_hidden_layers:
        raise ValueError("Expected frozen Qwen text layers in eval mode and three-channel positions")
    rope = lm.rotary_emb(hidden, positions)
    for layer in lm.layers:
        hidden = checkpoint(
            layer,
            hidden,
            position_embeddings=rope,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            use_cache=False,
            use_reentrant=False,
            preserve_rng_state=False,
        )
    return lm.norm(hidden)


class LanguageReplay:
    """Capture only selected common lengths with room for a full eager step."""

    def __init__(self, model, candidates, batch, budget_gib=13.25, check_every=1000, rematerialize=True):
        self.model = model
        self.allowed = set(candidates)
        self.rematerialize = rematerialize
        self.calls = {}
        self.batch = batch
        self.budget_gib = budget_gib
        self.check_every = check_every
        self.by_length = {}
        self.sizes = []
        self.checked = 0
        self.hits = 0
        self.misses = 0
        self.warmed = False

    def _shape(self, tokens, pos):
        length = pos.shape[-1]
        if length in self.by_length:
            return self.by_length[length]
        used = torch.cuda.memory_reserved() / 2**30
        # Keep spare space for vision backprop and unseen lengths on the 20 GiB GPU.
        guess = max([0.5, *self.sizes]) * 1.35
        # CUDA graph executables also use driver memory outside torch's allocator.
        free = torch.cuda.mem_get_info()[0] / 2**30
        if used + guess > self.budget_gib or free < guess + 3.0:
            self.allowed.discard(length)
            return None
        start = time.perf_counter()
        self.calls[length] = 0
        lm = self.model.model.language_model

        # Match the trainer exactly. Backward is captured outside autocast.
        @torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)
        def backbone(emb, positions):
            if self.rematerialize:
                return checkpointed_decoder(lm, emb, positions)
            return lm(
                inputs_embeds=emb,
                position_ids=positions,
                attention_mask={"full_attention": None, "linear_attention": None},
                use_cache=False,
                return_dict=True,
            ).last_hidden_state

        args = (tokens.detach().clone().requires_grad_(), pos.clone())
        captured = torch.cuda.make_graphed_callables(backbone, args, num_warmup_iters=2)
        self.by_length[length] = captured
        now = torch.cuda.memory_reserved() / 2**30
        self.sizes.append(now - used)
        print(
            "LM capture",
            length,
            "GiB",
            round(now, 3),
            "free",
            round(torch.cuda.mem_get_info()[0] / 2**30, 2),
            "seconds",
            round(time.perf_counter() - start, 2),
            flush=True,
        )
        return captured

    def __call__(self, batch, features):
        length = batch["input_ids"].shape[1]
        # Warm the NF4 backward cache outside capture. Otherwise persistent
        # first-use allocations count against the estimated per-shape budget.
        if not self.warmed or length not in self.allowed:
            self.warmed = True
            self.misses += 1
            return loss(self.model, batch, features)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            token, mask, pos = prompt_state(self.model, batch)
            embeddings = token.masked_scatter(mask, features.to(token.dtype))
        fn = self._shape(embeddings, pos)
        if fn is None:
            self.misses += 1
            return loss(self.model, batch, features)
        i = self.calls[length]
        if i < 2 or (self.check_every and i % self.check_every == 0):
            self._check(fn, batch, features, token, mask, pos)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            ce = task_loss(self.model, batch, fn(embeddings, pos))
        self.hits += 1
        self.calls[length] += 1
        return ce

    def _check(self, fn, batch, features, token, mask, pos):
        # Use disposable leaves to avoid writing gradients to either trained arm.
        a = features.detach().requires_grad_()
        ref = loss(self.model, batch, a)
        (ga,) = torch.autograd.grad(ref / self.batch, a)
        b = features.detach().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            candidate = task_loss(self.model, batch, fn(token.masked_scatter(mask, b.to(token.dtype)), pos))
        (gb,) = torch.autograd.grad(candidate / self.batch, b)
        torch.testing.assert_close(ref, candidate, rtol=0, atol=0)
        torch.testing.assert_close(ga, gb, rtol=0, atol=0)
        self.checked += 1

    def stats(self):
        return {
            "hits": self.hits,
            "misses": self.misses,
            "checks": self.checked,
            "lengths": sorted(self.by_length),
            "rematerialize": self.rematerialize,
        }
