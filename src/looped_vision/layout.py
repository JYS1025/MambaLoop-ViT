"""Qwen3.5 merge-group-contiguous patch order <-> spatial raster order."""

import torch


def native_to_raster_indices(height: int, width: int, merge: int, device=None):
    if min(height, width, merge) < 1 or height % merge or width % merge:
        raise ValueError("Patch grid must be positive and divisible by spatial merge size")
    return (
        torch.arange(height * width, device=device)
        .reshape(height // merge, width // merge, merge, merge)
        .permute(0, 2, 1, 3)
        .reshape(-1)
    )


def validate_image_geometry(grid_thw, merge, total_tokens):
    """Validate packed still-image geometry without allocating gate permutations."""
    if grid_thw is None or grid_thw.ndim != 2 or grid_thw.shape[1] != 3:
        raise ValueError("grid_thw must have shape [images, 3]")
    grids = grid_thw.tolist()
    total = 0
    for time, height, width in grids:
        if time != 1:
            raise NotImplementedError("Initial adapter supports still images only (grid_t=1)")
        if min(height, width, merge) < 1 or height % merge or width % merge:
            raise ValueError("Patch grid must be positive and divisible by spatial merge size")
        total += height * width
    if not grids or total != total_tokens:
        raise ValueError("Packed token count does not match image grid metadata")
    return grids


def image_layouts(grid_thw, merge, total_tokens, device):
    """Return independent still-image slices and reversible gather indices."""
    layouts = []
    offset = 0
    for _time, height, width in validate_image_geometry(grid_thw, merge, total_tokens):
        gather = native_to_raster_indices(height, width, merge, device)
        stop = offset + height * width
        layouts.append((slice(offset, stop), gather, torch.argsort(gather)))
        offset = stop
    return layouts
