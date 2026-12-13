"""An exploratory second visual pass with the same pixels, weights, grid and decoder length.

The first pass chooses a *sampling distribution*, without access to a decoder
answer. A separable monotone map redistributes the existing image samples.
This changes the observation at fixed token count. It is a different experiment
from the 12--19 hidden-state feedback head.
"""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from looped_vision.layout import native_to_raster_indices

from .encoder import run_blocks


@dataclass(frozen=True)
class Layout:
    height: int
    width: int
    patch: int = 16
    merge: int = 2

    def __post_init__(self):
        h, w, p = self.height, self.width, self.patch
        if min(h, w, p) < 1 or self.merge != 2 or h % 2 or w % 2:
            raise ValueError("Expected an even 2x2 merge grid")

    def raster(self, values):
        if len(values) != self.height * self.width:
            raise ValueError("Patch count does not match image")
        idx = native_to_raster_indices(self.height, self.width, self.merge, values.device)
        return values[idx].reshape(self.height, self.width, -1)

    def native(self, values):
        h, w = self.height, self.width
        if tuple(values.shape[:2]) != (h, w):
            raise ValueError("Expected a raster map")
        return values.reshape(h // 2, 2, w // 2, 2, -1).transpose(1, 2).reshape(h * w, -1)

    def image(self, pixels):
        h, w, p = self.height, self.width, self.patch
        if pixels.shape != (h * w, 3 * 2 * p * p):
            raise ValueError("Expected one RGB Qwen still image")
        # The image processor repeats each still patch twice on the time axis.
        rgb = self.raster(pixels).reshape(h, w, 3, 2, p, p)[:, :, :, 0]
        return rgb.permute(2, 0, 3, 1, 4).reshape(1, 3, h * p, w * p)

    def pixels(self, image):
        h, w, p = self.height, self.width, self.patch
        if image.shape != (1, 3, h * p, w * p):
            raise ValueError("Expected RGB with the original spatial dimensions")
        rgb = image.reshape(3, h, p, w, p).permute(1, 3, 0, 2, 4)
        return self.native(rgb.unsqueeze(3).expand(h, w, 3, 2, p, p))


def axis_mass(saliency, strength):
    """Patch widths in the second view. Every source patch retains positive area."""
    if saliency.ndim != 1 or not 0 <= strength < 1:
        raise ValueError("Expected a marginal distribution and a strength in [0,1)")
    smooth = F.pad(saliency[None, None, :], (1, 1), mode="replicate").flatten()
    smooth = 0.25 * (smooth[:-2] + 2 * smooth[1:-1] + smooth[2:])
    smooth = smooth.clamp_min(1e-8)
    return (1 - strength) / len(smooth) + strength * smooth / smooth.sum()


def sample_centers(mass, pixels_per_patch):
    """Map uniform output centers to the original image using an inverse CDF."""
    n = len(mass) * pixels_per_patch
    x = (torch.arange(n, device=mass.device, dtype=mass.dtype) + 0.5) / n
    edges = F.pad(mass.cumsum(0), (1, 0))
    idx = (torch.searchsorted(edges, x, right=True) - 1).clamp(0, len(mass) - 1)
    return (idx + (x - edges[idx]) / mass[idx]) / len(mass)


def resample(image, y, x):
    iy, ix = torch.meshgrid(y, x, indexing="ij")
    grid = 2 * torch.stack((ix, iy), -1).unsqueeze(0) - 1
    return F.grid_sample(image, grid, mode="bicubic", padding_mode="border", align_corners=False)


@dataclass(frozen=True)
class SpatialFeedback:
    shape: Layout
    y: torch.Tensor
    x: torch.Tensor
    uniform: bool

    @classmethod
    def from_gate(cls, shape, gate, strength, *, center=False):
        if gate.shape != (shape.height * shape.width, 1) or gate.dtype != torch.float32:
            raise ValueError("Expected one FP32 weight per patch")
        if center:

            def profile(n):
                t = (torch.arange(n, dtype=gate.dtype, device=gate.device) + 0.5) / n - 0.5
                return torch.exp(-0.5 * (t / 0.20) ** 2)

            density = profile(shape.height)[:, None] * profile(shape.width)[None, :]
        else:
            density = shape.raster(gate).squeeze(-1).pow(3)
        y = axis_mass(density.sum(1), strength)
        x = axis_mass(density.sum(0), strength)
        identity = strength == 0 or bool(((y.max() - y.min()) + (x.max() - x.min())) == 0)
        return cls(shape, y, x, identity)

    def view(self, pixels):
        if self.uniform:
            return pixels
        y = sample_centers(self.y, self.shape.patch)
        x = sample_centers(self.x, self.shape.patch)
        rgb = self.shape.image(pixels)
        shifted = resample(rgb, y, x).clamp(rgb.amin(), rgb.amax())
        return self.shape.pixels(shifted)

    def align(self, patches):
        """Interpolate second-pass features back to the original patch centers."""
        if self.uniform:
            return patches
        y = self.y.cumsum(0) - 0.5 * self.y
        x = self.x.cumsum(0) - 0.5 * self.x
        values = self.shape.raster(patches).permute(2, 0, 1)[None]
        restored = resample(values, y, x)[0].permute(1, 2, 0)
        return self.shape.native(restored)


def summary(engine, observed, head, question):
    """Reuse exactly the Direct controller. No new weights."""
    words = engine.model.model.get_input_embeddings()(question).float()
    update, logit = head(observed.entry, observed.first, words)
    state = observed.first + observed.first.square().mean(-1, keepdim=True).sqrt() * update
    return state, logit.sigmoid()


def finish(engine, state, observed):
    v = engine.vision
    tail = run_blocks(v.blocks, state, observed.metadata, engine.window.stop, len(v.blocks))
    return v.merger(tail)


def second_pass(engine, head, pixels, grid, question, anchor, controller, strength, *, center=False):
    _, h, w = grid
    shape = Layout(h, w, engine.vision.config.patch_size)
    plan = SpatialFeedback.from_gate(shape, controller, strength, center=center)
    new = engine.observe(plan.view(pixels), grid)
    state, _ = summary(engine, new, head, question)
    return state, anchor + 0.5 * (plan.align(state) - anchor), new
