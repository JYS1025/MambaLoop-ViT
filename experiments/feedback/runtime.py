"""FP32 Qwen vision and the exact, frozen NF4/BF16 VQA path.

Position setup follows the pinned Transformers Qwen3.5 vision implementation
(Apache-2.0). See THIRD_PARTY_NOTICES.txt. No transformer block is copied.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoProcessor
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.vision_utils import get_vision_interpolation_indices_and_weights, get_vision_position_ids

from experiments.window_spectral.runtime import gpu_lock, runtime
from looped_vision.gqa_data import VQADataset, file_hash
from looped_vision.model_runtime import parameter_hash
from looped_vision.trainer import read_checkpoint, restore_parameters
from looped_vision.training import answer_token_loss

from .encoder import Feedback, Window, apply_feedback, first_pass, patch_targets


class Questions(VQADataset):
    """Tokenize the original question alone, with no suffix, role tokens or answer."""

    def __init__(self, records, processor, config, *, train=False):
        super().__init__(records, processor, config, include_prompt=not train)
        self.training = train
        if train and any(r["source_split"] != "train" for r in records):
            raise ValueError("Only training questions may supply supervision")

    def __getitem__(self, index):
        r = self.records[index]
        out = super().__getitem__(index)
        ids = self.processor.tokenizer(r["question"], add_special_tokens=False, return_tensors="pt")[
            "input_ids"
        ][0]
        if not len(ids):
            raise ValueError("Empty question")
        out["question_ids"] = ids
        if self.training:
            _, height, width = out["profile"]["image_grid_thw"][0]
            out["target"] = patch_targets(r.get("boxes", []), height, width)
        return out


@dataclass
class Seen:
    entry: torch.Tensor
    first: torch.Tensor
    metadata: dict


class Encoder:
    """The prefix and first pass are frozen. The repeated pass and tail are differentiable."""

    def __init__(self, model, wrapper, window):
        self.model = model
        self.vision = wrapper.original
        self.window = window
        window.validate(len(self.vision.blocks))
        if self.vision.config._attn_implementation != "sdpa" or self.vision.spatial_merge_size != 2:
            raise ValueError("This implementation targets the pinned SDPA Qwen3.5 tower with 2x2 merging")
        if any(p.requires_grad for p in model.parameters()):
            raise ValueError("Freeze the entire starting model before constructing the feedback experiment")
        self.geometry = {}

    @torch.no_grad()
    def _layout(self, grid):
        v = self.vision
        if len(grid) != 3 or grid[0] != 1 or min(grid[1:]) <= 0 or any(n % 2 for n in grid[1:]):
            raise ValueError("Expected one even-sized Qwen still-image grid")
        if grid not in self.geometry:
            thw = torch.tensor([grid], device=v.device, dtype=torch.long)
            idx, weights = get_vision_interpolation_indices_and_weights(
                thw,
                num_grid_per_side=v.num_grid_per_side,
                mode=v.interpolation_mode,
                align_corners=v.interpolation_align_corners,
                spatial_merge_size=v.spatial_merge_size,
            )
            pos = (v.pos_embed(idx) * weights[:, :, None]).sum(1)
            coords = get_vision_position_ids(thw, v.spatial_merge_size)
            # Qwen's SDPA backend converts cu_seqlens to a Python list.
            # Keeping the equivalent two lengths on the CPU avoids repeated synchronization.
            n = grid[1] * grid[2]
            kw = {
                "position_embeddings": v.rotary_pos_emb(pos, coords),
                "max_seqlen": None,
                "cu_seqlens": torch.tensor([0, n], dtype=torch.int32, device="cpu"),
            }
            self.geometry[grid] = (pos, kw)
        return self.geometry[grid]

    @torch.no_grad()
    def observe(self, pixels, grid):
        if len(pixels) != grid[1] * grid[2] or pixels.ndim != 2:
            raise ValueError("Exactly one unpadded image is supported")
        with torch.autocast(device_type=pixels.device.type, enabled=False):
            pos, metadata = self._layout(tuple(grid))
            x = self.vision.patch_embed(pixels.float()) + pos
            entry, first = first_pass(self.vision.blocks, x, metadata, self.window)
        return Seen(entry, first, metadata)

    def merge(self, seen, question_ids=None, feedback=None, arm="base"):
        with torch.autocast(device_type=seen.first.device.type, enabled=False):
            if arm == "base":
                if feedback is not None:
                    raise ValueError("K=1 baseline cannot run a feedback module")
                update = logits = None
            else:
                if feedback is None or question_ids is None or question_ids.ndim != 1:
                    raise ValueError("Missing feedback or question-only IDs")
                question = self.model.model.get_input_embeddings()(question_ids).float()
                update, logits = feedback(seen.entry, seen.first, question)
            h = apply_feedback(
                self.vision.blocks, seen.entry, seen.first, seen.metadata, self.window, update, arm
            )
            merged = self.vision.merger(h)
            if merged.dtype != torch.float32:
                raise AssertionError("Vision boundary lost FP32")
            return merged, logits, update

    def new_head(self, config):
        return Feedback(
            self.vision.config.hidden_size,
            self.model.model.get_input_embeddings().weight.shape[1],
            width=config["width"],
            heads=config["heads"],
            max_relative=config["max_relative"],
        ).to(device=self.vision.device, dtype=torch.float32)


def batch_with_features(batch, features):
    """Use the Hugging Face multimodal cache interface without detaching image features."""
    result = {k: v for k, v in batch.items() if k != "pixel_values"}
    result["mm_encoder_outputs"] = {"image": BaseModelOutputWithPooling(pooler_output=(features,))}
    return result


def loss(model, batch, features):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return answer_token_loss(model, batch_with_features(batch, features))


def cuda_batch(batch):
    return {k: v.to(device="cuda", non_blocking=True) for k, v in batch.items()}


@contextmanager
def load(config, *, train=False):
    path = Path(config["base_checkpoint"])
    digest = file_hash(path)
    if digest != config["base_sha256"]:
        raise ValueError("K=1 checkpoint checksum mismatch")
    state = read_checkpoint(path)
    base = state["identity"]["config"]
    if base["loop"]["loops"] != 1 or state["state"]["samples_seen"] != 100000:
        raise ValueError("Unexpected starting model")
    training = base["training"]
    if training["checkpoint_vision"] or training["checkpoint_decoder"]:
        raise ValueError("An uncheckpointed frozen teacher is required")
    run = {**base, "training": {**training, "cache_frozen_nf4_backward": train}}
    window = Window(config["start"], config["stop"])
    with gpu_lock(), runtime(run) as (model, wrapper, parameters, metadata):
        source = state["identity"]["model"]
        for k in ("model_repo", "model_revision", "initial_trainable_sha256", "precision", "versions"):
            if metadata[k] != source[k]:
                raise ValueError(f"Incompatible pretrained weights or runtime: {k}")
        restore_parameters(parameters, state["parameters"])
        model.requires_grad_(False)
        model.eval()
        code = parameter_hash(parameters)
        if code != parameter_hash(state["parameters"]):
            raise AssertionError("K=1 adapter checksum changed during loading")
        proc = AutoProcessor.from_pretrained(training["model_path"], local_files_only=True)
        if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
            raise RuntimeError("TF32 must stay off")
        audit = {
            "base_adapter_sha256": code,
            "base_sha256": digest,
            "precision": metadata["precision"],
            "versions": metadata["versions"],
            "model_revision": metadata["model_revision"],
        }
        try:
            yield Encoder(model, wrapper, window), proc, training, audit
        finally:
            audit["unchanged"] = parameter_hash(parameters) == code and file_hash(path) == digest
            if not audit["unchanged"]:
                raise RuntimeError("The K=1 base changed")
