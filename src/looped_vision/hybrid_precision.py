"""Selective decoder quantization and explicit vision compute precision.

The visual tower includes its original merger. Its output is converted by the
pinned Qwen model to the language embedding dtype at the multimodal boundary;
that conversion remains differentiable. No whole-model float()/half() is used.
"""

import torch
from torch import nn


class VisionPrecisionBoundary(nn.Module):
    """Run a floating-point visual tower outside any enclosing autocast region."""

    def __init__(self, vision):
        super().__init__()
        self.vision = vision

    @property
    def config(self):
        return self.vision.config

    @property
    def dtype(self):
        return self.vision.dtype

    @property
    def device(self):
        return self.vision.device

    @property
    def spatial_merge_size(self):
        return self.vision.spatial_merge_size

    def forward(self, hidden_states, *args, **kwargs):
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            return self.vision(hidden_states.to(self.dtype), *args, **kwargs)


def load_precision_model(model_path, *, quantize_decoder=False, vision_dtype=torch.float32):
    """Load frozen BF16 language modules, optionally NF4 linear layers, on CUDA."""
    from transformers import BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

    options = {}
    if quantize_decoder:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            # The pinned 4bit quantizer also honors this skip list. Explicitly
            # retain the tied embedding/head and the complete visual subtree.
            llm_int8_skip_modules=["model.visual", "lm_head"],
        )
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
        **options,
    )
    model.model.visual.to(dtype=vision_dtype)
    model.requires_grad_(False)
    model.eval()
    assert model.lm_head.weight is model.model.language_model.embed_tokens.weight
    return model


def inject_shared_vision_lora(vision, *, start=12, stop=16, rank=8, alpha=16):
    """Mutate exactly the selected vision attention linears; preserve block IDs."""
    from peft import LoraConfig, inject_adapter_in_model

    targets = [f"blocks.{i}.attn.{name}" for i in range(start, stop) for name in ["qkv", "proj"]]
    if any(hasattr(module, "lora_A") for module in vision.modules()):
        raise ValueError("Vision LoRA is already installed")
    for name in targets:
        if type(vision.get_submodule(name)) is not nn.Linear:
            raise TypeError(f"Expected an unquantized vision linear: {name}")
    blocks = tuple(id(block) for block in vision.blocks)
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=targets,
        init_lora_weights=True,
    )
    adapted = inject_adapter_in_model(config, vision)
    if adapted is not vision or blocks != tuple(id(block) for block in vision.blocks):
        raise AssertionError("Adapter injection changed the shared vision block objects")
    actual = {name for name, module in vision.named_modules() if hasattr(module, "lora_A")}
    if actual != set(targets):
        raise AssertionError(f"Unexpected LoRA locations: {actual}")
    # In-place PEFT injection inherits the base layer's dtype. Keep trainable
    # adapter storage in FP32 even when the frozen vision weights are BF16.
    for name in targets:
        layer = vision.get_submodule(name)
        layer.lora_A.to(dtype=torch.float32)
        layer.lora_B.to(dtype=torch.float32)
    return targets


def select_vision_trainables(model, looped_vision):
    """Enable only the added LoRA/Gate, after every wrapper has been installed."""
    model.requires_grad_(False)
    parameters = {}
    for name, parameter in looped_vision.original.named_parameters():
        if ".lora_A." in name or ".lora_B." in name:
            parameter.requires_grad_(True)
            parameters[f"vision.{name}"] = parameter
    if looped_vision.gate is not None:
        for name, parameter in looped_vision.gate.named_parameters():
            parameter.requires_grad_(True)
            parameters[f"gate.{name}"] = parameter
    enabled = {id(p) for p in model.parameters() if p.requires_grad}
    if enabled != {id(p) for p in parameters.values()} or len(enabled) != len(parameters):
        raise AssertionError("Trainable whitelist or parameter registration mismatch")
    if any(p.requires_grad for p in model.model.language_model.parameters()):
        raise AssertionError("Language model must remain frozen")
    if not parameters:
        raise ValueError("No trainable vision adapter or gate")
    return parameters


def precision_audit(model):
    """Record actual storage types; a 4bit LLM still has floating non-linear modules."""
    import bitsandbytes as bnb

    quantized = []
    for name, module in model.named_modules():
        if isinstance(module, bnb.nn.Linear4bit):
            if not name.startswith("model.language_model."):
                raise AssertionError(f"Quantized a non-language module: {name}")
            if module.weight.quant_state is None or module.weight.quant_type != "nf4":
                raise AssertionError(f"Unmaterialized or non-NF4 weights: {name}")
            quantized.append(name)
    vision_dtypes = sorted({str(p.dtype) for p in model.model.visual.parameters() if p.is_floating_point()})
    return {
        "quantized_language_linear_count": len(quantized),
        "quantized_language_linears": quantized,
        "vision_parameter_dtypes": vision_dtypes,
        "embedding_dtype": str(model.model.language_model.embed_tokens.weight.dtype),
        "head_dtype": str(model.lm_head.weight.dtype),
        "embedding_head_tied": model.lm_head.weight is model.model.language_model.embed_tokens.weight,
        "language_trainable_parameters": sum(
            p.numel() for p in model.model.language_model.parameters() if p.requires_grad
        ),
        "model_parameter_storage_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
        "note": "Storage bytes exclude NF4 metadata, buffers, activations, and CUDA context; use measured VRAM too.",
    }
