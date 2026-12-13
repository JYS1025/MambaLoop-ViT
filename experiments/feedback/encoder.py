"""An anchored, question-dependent second pass over a frozen vision window.

The bypass is the untouched SFT model. The matched one-pass control applies
the same learned module directly at the window exit. Only the feedback arm
feeds first-pass information back to the window input and reuses its blocks.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from looped_vision.layout import native_to_raster_indices


@dataclass(frozen=True)
class Window:
    start: int = 12
    stop: int = 20

    def validate(self, depth):
        if not (0 <= self.start < self.stop <= depth):
            raise ValueError("Invalid half-open window")


class Feedback(nn.Module):
    """A shared patch scorer and bounded vector correction. One image, one question."""

    def __init__(self, vision_dim, text_dim, width=128, heads=4, max_relative=0.20):
        super().__init__()
        if min(vision_dim, text_dim, width, heads) < 1 or width % heads or not 0 < max_relative <= 1:
            raise ValueError("Invalid width, attention heads or residual scale")
        self.width, self.heads, self.max_relative = width, heads, max_relative
        self.visual = nn.Sequential(nn.Linear(2 * vision_dim, width), nn.LayerNorm(width))
        self.text = nn.Sequential(nn.Linear(text_dim, width), nn.LayerNorm(width))
        self.attention = nn.Linear(width, 2 * width)
        self.mix = nn.Sequential(nn.Linear(width * 3, width), nn.GELU(), nn.LayerNorm(width))
        self.score = nn.Linear(width, 1)
        self.direction = nn.Linear(width, vision_dim, bias=False)
        # A zero correction is exactly the pretrained path, yet the output
        # projection still receives gradients in the very first backward pass.
        for layer in (self.score, self.direction):
            nn.init.zeros_(layer.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, entry, first, question):
        if first.ndim != 2 or first.shape != entry.shape or question.ndim != 2 or not len(question):
            raise ValueError("Expected [patch, channel] and nonempty [word, channel] for one image")
        if any(t.dtype != torch.float32 for t in (entry, first, question)):
            raise TypeError("Feedback operates in FP32")

        def norm(x):
            return F.layer_norm(x, (x.shape[-1],))

        tokens = self.visual(torch.cat((norm(entry), norm(first)), dim=-1))
        words = self.text(norm(question))
        keys, values = self.attention(words).chunk(2, dim=-1)

        def split(t):
            return t.reshape(len(t), self.heads, -1).transpose(0, 1)

        q, k, v = map(split, (tokens, keys, values))
        weights = ((q @ k.transpose(1, 2)) * ((self.width // self.heads) ** -0.5)).softmax(-1)
        context = (weights @ v).transpose(0, 1).reshape_as(tokens)
        joint = self.mix(torch.cat([tokens, context, tokens * context], dim=-1))
        logits = self.score(joint)
        update = self.direction(joint).tanh() * logits.sigmoid() * self.max_relative
        return update, logits


def run_blocks(blocks, x, metadata, begin, end):
    for idx in range(begin, end):
        x = blocks[idx](x, **metadata)
    return x


def first_pass(blocks, hidden, metadata, window):
    window.validate(len(blocks))
    x = run_blocks(blocks, hidden, metadata, 0, window.start)
    first = run_blocks(blocks, x, metadata, window.start, window.stop)
    return x, first


def apply_feedback(blocks, entry, first, metadata, window, update, arm):
    """Run the matched exit adapter or a true second pass, then the same frozen tail."""
    if arm == "base":
        if update is not None:
            raise ValueError("Baseline must not consume a correction")
        h = first
    elif arm in ("direct", "loop"):
        source = entry if arm == "loop" else first
        if update is None or update.shape != source.shape:
            raise ValueError("An update is required for each patch")
        # The scale is per token, so ||delta||_2 <= max_relative * ||source||_2.
        scale = source.square().mean(dim=-1, keepdim=True).sqrt()
        h = source + scale * update
        if arm == "loop":
            h = run_blocks(blocks, h, metadata, window.start, window.stop)
    else:
        raise ValueError("Expected base, direct or loop")
    return run_blocks(blocks, h, metadata, window.stop, len(blocks))


def patch_targets(boxes, height, width, merge=2):
    """Fractional patch coverage, reordered from raster into native merge-group order.

    Only the auxiliary training loss sees these annotations. Overlapping boxes use
    the maximum coverage to avoid double counting.
    """
    if len(boxes) == 0:
        return None
    xy = torch.as_tensor(boxes, dtype=torch.float32)
    if (
        xy.ndim != 2
        or xy.shape[1] != 4
        or not torch.isfinite(xy).all()
        or (xy < 0).any()
        or (xy > 1).any()
        or (xy[:, :2] >= xy[:, 2:]).any()
    ):
        raise ValueError("Invalid normalized training boxes")

    def overlap(axis, n):
        u = torch.arange(n, dtype=torch.float32)
        lo = xy[:, axis, None] * n
        hi = xy[:, axis + 2, None] * n
        return (torch.minimum(u + 1, hi) - torch.maximum(u, lo)).clamp_min(0.0)

    raster = (overlap(0, width)[:, None, :] * overlap(1, height)[:, :, None]).amax(dim=0).flatten()
    # Full-image labels contain no localization information.
    if not 0 < float(raster.sum()) < 0.90 * height * width:
        return None
    native = torch.empty_like(raster)
    native[native_to_raster_indices(height, width, merge)] = raster
    return native[:, None]


def grounding_loss(logits, target):
    """Equal total weight for foreground/background. Missing boxes are never negatives."""
    if target is None:
        return logits.sum() * 0.0
    if target.shape != logits.shape:
        raise ValueError("Training mask and gate must have identical shape")
    neg = 1 - target
    pos_loss = (F.softplus(-logits) * target).sum() / target.sum().clamp_min(1e-8)
    neg_loss = (F.softplus(logits) * neg).sum() / neg.sum().clamp_min(1e-8)
    return 0.5 * (pos_loss + neg_loss)
