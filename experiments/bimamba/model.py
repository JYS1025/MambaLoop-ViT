"""A question-conditioned proposal and a spatial gate *after* a full shared-window candidate."""

import os
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from experiments.feedback.encoder import Feedback, run_blocks
from looped_vision.layout import native_to_raster_indices

METHODS = ("mlp", "bimamba")
ARMS = ("direct", "loop")
CONFIG = {
    "d_model": 128,
    "d_state": 64,
    "d_conv": 4,
    "expand": 2,
    "headdim": 64,
    "chunk_size": 128,
    "use_mem_eff_path": False,
}
MLP_WIDTH = 456


def mixer(kind):
    if kind == "mlp":
        return nn.Sequential(nn.Linear(128, MLP_WIDTH), nn.GELU(), nn.Linear(MLP_WIDTH, 128))
    if kind != "bimamba":
        raise ValueError("Expected mlp or bimamba")
    if os.environ.get("TRITON_F32_DEFAULT") != "ieee" or os.environ.get("MAMBA_DETERMINISTIC") != "1":
        raise RuntimeError("Set TRITON_F32_DEFAULT=ieee and MAMBA_DETERMINISTIC=1 before importing Triton")
    # Keep imports optional. CPU audits, the MLP and the base model do not need Mamba.
    from mamba_ssm import Mamba2

    return Mamba2(**CONFIG)


class Scan(nn.Module):
    """Each batch element is an independent image with its own forward and reverse scan."""

    def __init__(self, kind):
        super().__init__()
        self.left = mixer(kind)
        self.right = mixer(kind)

    def forward(self, raster):
        if raster.ndim != 3 or raster.shape[-1] != 128 or raster.dtype != torch.float32:
            raise ValueError("Expected FP32 raster sequences [batch, patches, 128]")
        a = self.left(raster)
        b = self.right(raster.flip(1)).flip(1)
        return torch.cat([a, b], -1)


def rms(x):
    return x.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)


class Acceptance(nn.Module):
    """Gate generation depends on the actual candidate and the question-conditioned proposal."""

    def __init__(self, dim, kind):
        super().__init__()
        # All parameters outside Scan have the same initialization in the two controls.
        self.features = nn.Linear(2 * dim, 128)
        self.norm = nn.LayerNorm(128)
        self.fusion = nn.Sequential(nn.Linear(256, 128, bias=False), nn.LayerNorm(128))
        self.readout = nn.Linear(128, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.constant_(self.readout.bias, -2.0)
        self.scan = Scan(kind)

    def forward(self, first, delta, proposal, grid, *, shuffle=None):
        t, h, w = map(int, grid)
        if (
            t != 1
            or first.ndim != 2
            or len(first) != h * w
            or first.shape != delta.shape
            or proposal.shape != (h * w, 128)
        ):
            raise ValueError("Expected one intact patch grid for one still image")
        scale = rms(first)
        z = self.norm(self.features(torch.cat((first / scale, delta / scale), dim=-1)) + proposal)
        order = native_to_raster_indices(h, w, 2, z.device)
        if shuffle is not None:
            # Shuffle the raster *before* both scans and invert the joint ordering afterward.
            if shuffle.shape != order.shape or not torch.equal(
                shuffle.sort().values, torch.arange(h * w, device=z.device)
            ):
                raise ValueError("Expected a permutation of the image positions")
            order = order[shuffle]
        x = z[order].unsqueeze(0)
        seq = self.scan(x).squeeze(0)
        scores = self.readout(self.fusion(seq))
        if scores.dtype != torch.float32:
            raise ValueError("Gate precision changed")
        return scores[order.argsort()].sigmoid()


class Proposal(Feedback):
    """Keep the original projection initialization. Separate the box readout from the actual gate."""

    def __init__(self, vision_dim, text_dim):
        super().__init__(vision_dim, text_dim, width=128, heads=4, max_relative=0.2)

    def forward(self, entry, first, question):
        if entry.ndim != 2 or entry.shape != first.shape or question.ndim != 2 or not len(question):
            raise ValueError("One question and one image are required")
        if any(x.dtype != torch.float32 for x in (entry, first, question)):
            raise TypeError("Expected FP32 features")

        def norm(x):
            return F.layer_norm(x, (x.size(-1),))

        patches = self.visual(torch.cat([norm(entry), norm(first)], dim=-1))
        k, v = self.attention(self.text(norm(question))).chunk(2, dim=-1)

        def heads(x):
            return x.reshape(len(x), self.heads, -1).transpose(0, 1)

        query, key, value = map(heads, (patches, k, v))
        prob = ((query @ key.transpose(1, 2)) * ((self.width // self.heads) ** -0.5)).softmax(-1)
        text = (prob @ value).transpose(0, 1).reshape_as(patches)
        joint = self.mix(torch.cat([patches, text, patches * text], dim=-1))
        # The auxiliary classifier has no direct influence on the acceptance scalar.
        return joint, self.max_relative * self.direction(joint).tanh(), self.score(joint)


@dataclass
class Candidate:
    first: torch.Tensor
    delta: torch.Tensor
    latent: torch.Tensor
    proposal: torch.Tensor
    location_logits: torch.Tensor
    gate: torch.Tensor

    def state(self, gate=None):
        g = self.gate if gate is None else gate
        if g.shape != self.gate.shape:
            raise ValueError("One scalar per patch is required")
        return self.first + g * self.delta


class Head(nn.Module):
    def __init__(self, vision_dim, text_dim, kind):
        super().__init__()
        self.proposal = Proposal(vision_dim, text_dim)
        self.accept = Acceptance(vision_dim, kind)

    def forward(self, blocks, window, seen, question, grid, arm):
        if arm not in ARMS:
            raise ValueError("Unknown candidate type")
        x, first = seen.entry, seen.first
        z, d, loc = self.proposal(x, first, question)
        source = x if arm == "loop" else first
        candidate = source + rms(source) * d
        if arm == "loop":
            candidate = run_blocks(blocks, candidate, seen.metadata, window.start, window.stop)
        delta = candidate - first
        gate = self.accept(first, delta, z, grid)
        return Candidate(first, delta, z, d, loc, gate)


def new_head(engine, kind):
    return Head(
        engine.vision.config.hidden_size, engine.model.model.get_input_embeddings().weight.shape[1], kind
    ).to(engine.vision.device)


def propose(engine, seen, ids, grid, head, arm):
    with torch.autocast(device_type=seen.entry.device.type, enabled=False):
        words = engine.model.model.get_input_embeddings()(ids).float()
        return head(engine.vision.blocks, engine.window, seen, words, grid, arm)


def finish(engine, seen, state):
    with torch.autocast(device_type=state.device.type, enabled=False):
        tower = engine.vision
        y = run_blocks(tower.blocks, state, seen.metadata, engine.window.stop, len(tower.blocks))
        return tower.merger(y)
