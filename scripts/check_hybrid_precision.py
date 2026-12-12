#!/usr/bin/env python3
"""Check actual Qwen3.5 NF4-decoder / FP32-vision forward and adapter backward.

The synthetic examples test numerical connectivity, not VQA quality. Each run
loads a fresh pinned checkpoint. Use separate processes for precision comparisons.
"""

import argparse
import gc
import importlib.metadata
import json
import platform
import statistics
import subprocess
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import torch
import transformers
from PIL import Image
from transformers import AutoProcessor

from looped_vision.data import prepare_vqa
from looped_vision.experiment import move, seed_all, sync
from looped_vision.hybrid_precision import (
    VisionPrecisionBoundary,
    inject_shared_vision_lora,
    load_precision_model,
    precision_audit,
    select_vision_trainables,
)
from looped_vision.qwen35 import LoopSpec, installed_loop
from looped_vision.training import answer_token_loss, memory_snapshot


def run(args, result, save):
    device = torch.device("cuda:0")
    seed_all(42)
    # FP32 means FP32 matmul/conv here, rather than TF32 acceleration.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    vision_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    model = load_precision_model(
        args.model, quantize_decoder=args.precision == "hybrid", vision_dtype=vision_dtype
    )
    result["phase"] = "loaded"
    result["loaded_audit"] = precision_audit(model)
    audit = result["loaded_audit"]
    assert audit["vision_parameter_dtypes"] == [str(vision_dtype)]
    assert (audit["quantized_language_linear_count"] > 0) == (args.precision == "hybrid")
    result["load_memory"] = memory_snapshot(device)
    save()

    targets = inject_shared_vision_lora(model.model.visual)
    result["lora_targets"] = targets
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    data_dir = Path("artifacts/hybrid_precision")
    data_dir.mkdir(parents=True, exist_ok=True)
    image_path = data_dir / f"red_{args.resolution}.png"
    Image.new("RGB", (args.resolution, args.resolution), (220, 30, 30)).save(image_path)
    full, prompt = prepare_vqa(
        processor,
        {
            "image": str(image_path),
            "question": "What color is this image? Answer with the color name.",
            "answer": " ".join(["red"] * args.answer_words),
        },
        args.resolution,
        torch.device("cpu"),
        args.answer_words + 32,
        args.answer_words + 256,
    )
    result["input"] = {
        "resolution": args.resolution,
        "sequence_length": full["input_ids"].shape[1],
        "supervised_tokens": int(full["labels"].ne(-100).sum()),
        "image_grid_thw": full["image_grid_thw"].tolist(),
    }

    # Compare the K=1 adapter with this same precision/quantization reference.
    # A quantized model is not required to match the BF16 model's logits.
    batch = move(full, device)
    pixel = batch["pixel_values"].to(vision_dtype)
    grid = batch["image_grid_thw"]
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    original = model.model.visual
    model.model.visual = VisionPrecisionBoundary(original)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        reference_vision = model.model.visual(pixel, grid_thw=grid).pooler_output
        reference_logits = model(**inputs, use_cache=False, logits_to_keep=1).logits
    model.model.visual = original
    with installed_loop(model, LoopSpec("lstm", 1)) as one:
        model.model.visual = VisionPrecisionBoundary(one)
        calls = []
        hook = one.gate.register_forward_hook(lambda *_: calls.append(1))
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            actual_vision = model.model.visual(pixel, grid_thw=grid).pooler_output
            actual_logits = model(**inputs, use_cache=False, logits_to_keep=1).logits
        hook.remove()
        torch.testing.assert_close(actual_vision, reference_vision, rtol=0, atol=0)
        torch.testing.assert_close(actual_logits, reference_logits, rtol=0, atol=0)
        assert not calls
        result["k1_equivalence"] = {
            "vision_max_abs_error": float((actual_vision - reference_vision).abs().max()),
            "logits_max_abs_error": float((actual_logits - reference_logits).abs().max()),
            "gate_calls": len(calls),
        }
    del batch, inputs, pixel, grid, reference_vision, reference_logits, actual_vision, actual_logits, one
    gc.collect()
    torch.cuda.empty_cache()

    spec = LoopSpec(args.method, args.loops, 12, 16, 128, -2.0, checkpoint_vision=True)
    result["spec"] = asdict(spec)
    with installed_loop(model, spec) as wrapper:
        model.model.visual = VisionPrecisionBoundary(wrapper)
        trainables = select_vision_trainables(model, wrapper)
        expected = 196608 + (394625 if args.method == "lstm" else 0)
        assert sum(p.numel() for p in trainables.values()) == expected
        assert all(p.dtype == torch.float32 for p in trainables.values())
        before = {n: p.detach().cpu().clone() for n, p in trainables.items()}
        result["trainable_parameters"] = expected
        result["trainable_names"] = list(trainables)
        optimizer = torch.optim.AdamW(trainables.values(), lr=1e-4, weight_decay=0.0)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        observed = {"vision_linear_output_dtypes": set(), "language_input_dtypes": set()}
        retained = {}

        def observe_linear(_module, _inputs, output):
            observed["vision_linear_output_dtypes"].add(str(output.dtype))

        def observe_vision(_module, _inputs, output):
            observed["vision_output_dtype"] = str(output.pooler_output.dtype)
            if torch.is_grad_enabled():
                output.pooler_output.retain_grad()
                retained["vision"] = output.pooler_output

        def observe_language(_module, _inputs, kwargs):
            observed["language_input_dtypes"].add(str(kwargs["inputs_embeds"].dtype))

        handles = [
            wrapper.original.blocks[12].attn.qkv.register_forward_hook(observe_linear),
            model.model.visual.register_forward_hook(observe_vision),
            model.model.language_model.register_forward_pre_hook(observe_language, with_kwargs=True),
        ]
        durations = []
        history = []
        gradient_history = {name: 0.0 for name in trainables}
        result["phase"] = "backward"
        save()
        for step in range(args.warmup_updates + args.timed_updates):
            if step == args.warmup_updates:
                torch.cuda.reset_peak_memory_stats()
            sync(device)
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            bridge_norms = []
            for _ in range(args.accumulation):
                batch = move(full, device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = answer_token_loss(model, batch)
                assert torch.isfinite(loss)
                (loss / args.accumulation).backward()
                bridge = retained.pop("vision")
                assert bridge.grad is not None and torch.isfinite(bridge.grad).all()
                bridge_norms.append(float(bridge.grad.float().norm()))
                assert bridge_norms[-1] > 0
                value = loss.detach().item()
                del batch, loss, bridge
            for name, parameter in trainables.items():
                assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
                gradient_history[name] += float(parameter.grad.norm())
            assert not any(p.grad is not None for p in model.parameters() if not p.requires_grad)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainables.values(), 1.0, error_if_nonfinite=True)
            assert grad_norm > 0
            optimizer.step()
            sync(device)
            elapsed = time.perf_counter() - start
            row = {
                "step": step + 1,
                "warmup": step < args.warmup_updates,
                "seconds": elapsed,
                "answer_nll": value,
                "vision_output_gradient_norm_min": min(bridge_norms),
            }
            history.append(row)
            if not row["warmup"]:
                durations.append(elapsed)
            print(json.dumps(row), flush=True)
        for handle in handles:
            handle.remove()
        assert observed["vision_linear_output_dtypes"] == {str(vision_dtype)}
        assert observed["vision_output_dtype"] == str(vision_dtype)
        assert observed["language_input_dtypes"] == {"torch.bfloat16"}
        if args.method == "lstm" and args.loops >= 3:
            assert gradient_history["gate.cell.weight_hh"] > 0
        assert all(v > 0 for n, v in gradient_history.items() if ".lora_" in n)
        deltas = {n: float((p.detach().cpu() - before[n]).norm()) for n, p in trainables.items()}
        assert all(v > 0 for n, v in deltas.items() if ".lora_" in n)
        result.update(
            dtype_observations={k: sorted(v) if isinstance(v, set) else v for k, v in observed.items()},
            gradient_norm_sums=gradient_history,
            parameter_update_norms=deltas,
            training_history=history,
            seconds_per_example=statistics.mean(durations) / args.accumulation,
            mean_optimizer_update_seconds=statistics.mean(durations),
            training_memory=memory_snapshot(device),
            final_audit=precision_audit(model),
        )
        save()

        model.eval()
        torch.cuda.reset_peak_memory_stats()
        prompt_batch = move(prompt, device)
        sync(device)
        start = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            ids = model.generate(**prompt_batch, do_sample=False, max_new_tokens=16, use_cache=True)
        sync(device)
        result["generation"] = {
            "seconds": time.perf_counter() - start,
            "new_tokens": ids.shape[1] - prompt_batch["input_ids"].shape[1],
            "prediction": processor.tokenizer.decode(
                ids[0, prompt_batch["input_ids"].shape[1] :], skip_special_tokens=True
            ),
            "memory": memory_snapshot(device),
        }
        model.gradient_checkpointing_disable()
    result.update(status="passed", phase="complete")
    save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="artifacts/checkpoints/Qwen3.5-2B")
    parser.add_argument("--precision", choices=["bf16", "vision-fp32", "hybrid"], default="hybrid")
    parser.add_argument("--resolution", type=int, default=384)
    parser.add_argument("--answer-words", type=int, default=16)
    parser.add_argument("--method", choices=["lstm", "naive"], default="lstm")
    parser.add_argument("--loops", type=int, default=3)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--warmup-updates", type=int, default=1)
    parser.add_argument("--timed-updates", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("reports/hybrid_precision/check.json"))
    args = parser.parse_args()
    if min(args.warmup_updates, args.timed_updates) < 1 or args.accumulation < 1:
        raise ValueError("Positive warmup/timed updates and accumulation required")
    result = {
        "status": "running",
        "phase": "load",
        "claim_boundary": "Synthetic feasibility/gradient test, not a VQA accuracy comparison",
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": importlib.metadata.version("peft"),
            "bitsandbytes": importlib.metadata.version("bitsandbytes"),
        },
        "transformers_commit": subprocess.check_output(
            ["git", "-C", "third_party/transformers", "rev-parse", "HEAD"], text=True
        ).strip(),
        "model_provenance": json.loads((Path(args.model) / "research_provenance.json").read_text()),
        "gpu": torch.cuda.get_device_name(),
        "tf32": False,
        "decoder_compute_dtype": "torch.bfloat16",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(result, indent=2) + "\n")

    save()
    try:
        run(args, result, save)
    except Exception as exc:
        result.update(
            status="failed", error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc()
        )
        save()
        raise
    print("Results:", args.output, flush=True)


if __name__ == "__main__":
    main()
