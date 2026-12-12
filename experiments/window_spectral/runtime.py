"""Fresh NF4-decoder/FP32-vision runtime for the new experiment family."""

import fcntl
import json
from contextlib import contextmanager
from pathlib import Path

import torch

from looped_vision import model_runtime
from looped_vision.delta_execution import delta_execution
from looped_vision.frozen_nf4_cache import frozen_nf4_backward_cache
from looped_vision.gqa_data import file_hash
from looped_vision.hybrid_precision import (
    VisionPrecisionBoundary,
    load_precision_model,
    precision_audit,
    select_vision_trainables,
)
from looped_vision.qwen35 import LoopSpec, installed_loop

from .adapters import inject_adapters
from .config import ROOT


@contextmanager
def gpu_lock():
    path = ROOT / "artifacts/locks/qwen35_gpu0.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("The shared GPU lock is held by another experiment") from error
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@contextmanager
def runtime(config, *, before_adapter=None):
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA")
    base = config["training"]
    model_runtime.configure(base)
    torch.cuda.set_per_process_memory_fraction(base["gpu_memory_fraction"])
    metadata = model_runtime.environment()
    metadata["extension_source_sha256"] = {
        p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))
    }
    lock = json.loads((ROOT / "upstream.lock.json").read_text())["checkpoint"]
    provenance = json.loads((Path(base["model_path"]) / "research_provenance.json").read_text())
    if provenance["repo"] != lock["repository"] or provenance["revision"] != lock["revision"]:
        raise ValueError("Model provenance differs from upstream.lock.json")
    model = load_precision_model(base["model_path"], quantize_decoder=True, vision_dtype=torch.float32)
    audit = precision_audit(model)
    if audit["vision_parameter_dtypes"] != ["torch.float32"] or not audit["quantized_language_linear_count"]:
        raise AssertionError("Expected FP32 vision and NF4 decoder")
    loop = config["loop"]
    if loop["stop"] > len(model.model.visual.blocks):
        raise ValueError("Loop interval exceeds vision depth")
    if before_adapter is not None:
        before_adapter(model)
    model_runtime.seed_all(base["seed"] + 101)
    adapter = config["adapter"]
    adapter_metadata = inject_adapters(
        model.model.visual,
        scope=adapter["scope"],
        start=loop["start"],
        stop=loop["stop"],
        rank=adapter["rank"],
        alpha=adapter["alpha"],
        initialization=adapter["initialization"],
        cache_path=adapter["init_cache"],
    )
    spec = LoopSpec(
        "naive",
        loop["loops"],
        loop["start"],
        loop["stop"],
        checkpoint_vision=base["checkpoint_vision"],
        independent_images=base["independent_images"],
    )
    with installed_loop(model, spec) as wrapper, delta_execution(base["delta_backend"]):
        model.model.visual = VisionPrecisionBoundary(wrapper)
        parameters = select_vision_trainables(model, wrapper)
        if any(p.dtype != torch.float32 for p in parameters.values()):
            raise AssertionError("Trainable parameters must remain FP32")
        metadata.update(
            model_repo=provenance["repo"],
            model_revision=provenance["revision"],
            adapter=adapter_metadata,
            initial_trainable_sha256=model_runtime.parameter_hash(parameters),
            trainable_parameters=sum(p.numel() for p in parameters.values()),
            loop=loop,
            vision_block_executions=len(wrapper.blocks)
            + (loop["stop"] - loop["start"]) * (loop["loops"] - 1),
            precision_audit=audit,
            precision={"decoder_storage": "NF4", "decoder_compute": "BF16", "vision": "FP32", "tf32": False},
        )
        if base["checkpoint_decoder"]:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_disable()
        model_runtime.seed_all(base["seed"])
        try:
            with frozen_nf4_backward_cache(model, enabled=base["cache_frozen_nf4_backward"]):
                yield model, wrapper, parameters, metadata
        finally:
            model.gradient_checkpointing_disable()
