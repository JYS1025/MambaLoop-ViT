"""Bounded, read-only counterfactual diagnostics; never creates an optimizer.

Use the production precision path. Loop overrides are diagnostic interventions,
not new trained models or confirmatory final-set results. All QA interventions
use dev/train only; finished checkpoints and their source/config are untouched.
"""
import fcntl
import hashlib
import json
import statistics as st
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoProcessor

from looped_vision.gqa_data import VQADataset, file_hash, read_manifest
from looped_vision.model_runtime import load_config, parameter_hash, runtime
from looped_vision.trainer import atomic_json, read_checkpoint, restore_parameters
from looped_vision.training import answer_token_loss, memory_snapshot

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/looping_gap"
CHECKPOINTS = {
    "k1_trained": ROOT / "artifacts/runs/gqa_k1_100k_seed42/P0/checkpoints/best.pt",
    "k3_trained": ROOT / "artifacts/runs/gqa_naive_100k_seed42/P1/checkpoints/best.pt",
}


def move(batch):
    return {k: v.cuda() for k, v in batch.items()}


def cosine(a, b):
    return float(F.cosine_similarity(a.float(), b.float(), dim=-1).mean())


def geometry(h):
    h = h.float()
    units = F.normalize(h, dim=-1)
    n = len(h)
    return {
        "rms": float(h.square().mean().sqrt()),
        "mean_token_norm": float(h.norm(dim=-1).mean()),
        "token_pair_cosine": float((units.sum(0).square().sum() - n) / (n * (n-1))),
        "centered_energy_fraction": float((h-h.mean(0)).square().sum() / h.square().sum()),
    }


def gradient_decomposition(model, wrapper, parameters, items):
    """Decompose tied LoRA gradients by invocation, verify against autograd."""
    results = []
    for item in items:
        model.zero_grad(set_to_none=True)
        cache, counters, contributions, handles = {}, {}, {}, []
        for name, layer in wrapper.original.named_modules():
            if not hasattr(layer, "lora_A"):
                continue
            a, b = layer.lora_A["default"], layer.lora_B["default"]

            def save_a(module, args, output, name=name):
                call = counters.get(name, 0)
                counters[name] = call + 1
                cache[(name, call)] = args[0].detach()

            def save_b(module, args, output, name=name, b=b):
                call = counters[name] - 1
                x, z = cache[(name, call)], args[0].detach()

                def backward(dy):
                    with torch.autocast("cuda", enabled=False):
                        d = dy.detach().float().reshape(-1, dy.shape[-1])
                        xx, zz = x.float().reshape(-1, x.shape[-1]), z.float().reshape(-1, z.shape[-1])
                        contributions[(f"vision.{name}.lora_A.default.weight", call)] = (
                            (d @ b.weight.detach().float()).T @ xx).cpu()
                        contributions[(f"vision.{name}.lora_B.default.weight", call)] = (d.T @ zz).cpu()
                output.register_hook(backward)

            handles.extend([a.register_forward_hook(save_a), b.register_forward_hook(save_b)])
        try:
            with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                loss = answer_token_loss(model, move(item["full"]))
            loss.backward()
            assert set(counters.values()) == {3}, counters
            vectors = [torch.cat([contributions[(n, call)].reshape(-1) for n in parameters]) for call in range(3)]
            actual = torch.cat([p.grad.detach().cpu().reshape(-1) for p in parameters.values()])
            summed = sum(vectors)
            error = (summed - actual).abs().max().item()
            assert torch.allclose(summed, actual, rtol=0.001, atol=3e-5), error
            norms = [float(v.norm()) for v in vectors]
            results.append({
                "id": item["id"], "loss": float(loss.detach()), "per_loop_grad_norm": norms,
                "pair_cosines": {f"{a+1}_{b+1}": cosine(vectors[a][None], vectors[b][None])
                                 for a,b in [(0,1),(0,2),(1,2)]},
                "cancellation_ratio": float(summed.norm()) / sum(norms),
                "reconstruction_max_abs_error": error,
                "all_trainables_have_finite_grad": all(p.grad is not None and torch.isfinite(p.grad).all()
                                                       for p in parameters.values()),
            })
        finally:
            for h in handles:
                h.remove()
            model.zero_grad(set_to_none=True)
        print(json.dumps({"stage": "gradient", "sample": len(results), **results[-1]}), flush=True)
    return results


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / "artifacts/locks/qwen35_gpu0.lock").open("a+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = {**load_config(ROOT / "configs/gqa_naive_100k.json"), "parallel_examples": 1, "num_workers": 0}
    processor = AutoProcessor.from_pretrained(config["model_path"], local_files_only=True)
    records = read_manifest(config["dev_manifest"], role="dev")
    # Answer-independent, fixed hash selection; no selection on model success.
    selected = sorted(records, key=lambda r: hashlib.sha256(("loop-diagnostic-v1:"+r["id"]).encode()).hexdigest())[:128]
    dataset = VQADataset(selected, processor, config, include_prompt=True)
    items = [dataset[i] for i in range(len(dataset))]
    train = VQADataset(read_manifest(config["train_manifest"], role="train")[:8], processor, config)
    train_items = [train[i] for i in range(len(train))]
    result = {"status": "running", "scope": "Dev counterfactual, train gradients; no optimizer or final-set tuning",
              "dev_ids": [r["id"] for r in selected], "greedy_ids": [r["id"] for r in selected[:64]],
              "checkpoints": {k:{"path":str(p),"sha256":file_hash(p)} for k,p in CHECKPOINTS.items()},
              "variants": {}, "gradients": {}, "manual_equivalence": []}
    atomic_json(OUT / "gpu_diagnostics.json", result)
    started = time.time()
    with runtime(config, "P1") as (model, wrapper, parameters, metadata):
        model.eval()
        original_spec = wrapper.spec
        result["metadata"] = metadata
        initial = {n:p.detach().cpu().clone() for n,p in parameters.items()}
        references, pretrained = {}, {}
        for adapter in ["untrained", "k1_trained", "k3_trained"]:
            restore_parameters(parameters, initial if adapter == "untrained" else read_checkpoint(CHECKPOINTS[adapter])["parameters"])
            before_hash = parameter_hash(parameters)
            if adapter == "untrained":
                for item in items[:4]:
                    batch = move(item["full"])
                    pixels, grid = batch["pixel_values"].float(), batch["image_grid_thw"]
                    wrapper.spec = replace(original_spec, method="naive", loops=1)
                    with torch.no_grad():
                        native = wrapper(pixels, grid).pooler_output.detach()
                    wrapper.spec = replace(wrapper.spec, checkpoint_vision=True)
                    with torch.enable_grad():
                        manual = wrapper(pixels, grid).pooler_output.detach()
                    err = float((native-manual).abs().max())
                    assert torch.equal(native, manual), err
                    result["manual_equivalence"].append({"id":item["id"], "grid":grid.tolist(), "max_abs_error":err})
                    del batch, pixels, grid, native, manual
            for loops in [1, 2, 3]:
                wrapper.spec = replace(original_spec, method="naive", loops=loops)
                losses, predictions, traces = [], [], []
                captured = {}
                capture_active = [False]

                def capture(stage):
                    def hook(module, args, output):
                        if capture_active[0]:
                            captured.setdefault(stage, []).append(output.detach().float().cpu())
                    return hook

                handles = [wrapper.original.blocks[i].register_forward_hook(capture(name))
                           for i,name in [(11,"pre"),(15,"shared"),(23,"post")]]
                handles.append(wrapper.original.merger.register_forward_hook(capture("merged")))
                try:
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        for index,item in enumerate(items):
                            captured.clear()
                            capture_active[0] = index < 16
                            loss = answer_token_loss(model, move(item["full"]))
                            losses.append(float(loss))
                            assert torch.isfinite(loss)
                            capture_active[0] = False
                            if index < 16:
                                h = captured["shared"]
                                assert len(h) == loops
                                trace = {"id": item["id"], "pre": geometry(captured["pre"][0]),
                                         "shared": [geometry(x) for x in h], "post": geometry(captured["post"][0]),
                                         "merged": geometry(captured["merged"][0]),
                                         "shared_cosine_to_first": [cosine(h[0],x) for x in h]}
                                for stage in ["post", "merged"]:
                                    value = captured[stage][0]
                                    if loops == 1:
                                        references[(adapter,index,stage)] = value
                                        if adapter == "untrained": pretrained[(index,stage)] = value
                                    base = references[(adapter,index,stage)]
                                    trace[f"{stage}_cosine_to_same_adapter_k1"] = cosine(value,base)
                                    trace[f"{stage}_relative_l2_to_same_adapter_k1"] = float((value-base).norm()/base.norm())
                                    trace[f"{stage}_cosine_to_pretrained_k1"] = cosine(value,pretrained[(index,stage)])
                                traces.append(trace)
                            if index < 64:
                                prompt = move(item["prompt"])
                                output = model.generate(**prompt, do_sample=False, max_new_tokens=config["max_new_tokens"], use_cache=True)
                                ids = output[0,prompt["input_ids"].shape[1]:].tolist()
                                raw = processor.tokenizer.decode(ids,skip_special_tokens=True)
                                predictions.append({"id": item["id"], "prediction": raw.strip(), "answer":selected[index]["answer"]})
                                del prompt, output
                            if (index+1) % 32 == 0:
                                print(json.dumps({"adapter":adapter,"loops":loops,"examples":index+1}), flush=True)
                finally:
                    for handle in handles: handle.remove()
                key = f"{adapter}_K{loops}"
                result["variants"][key] = {"answer_nll_128":st.mean(losses), "greedy_accuracy_64":st.mean(p["prediction"]==p["answer"] for p in predictions),
                                            "losses":losses, "predictions":predictions, "traces_16":traces}
                atomic_json(OUT / "gpu_diagnostics.json",result)
                print(json.dumps({"stage":"variant_complete","key":key,"nll":st.mean(losses),"accuracy":result["variants"][key]["greedy_accuracy_64"]}),flush=True)
            if adapter == "k3_trained":
                result["gradients"][adapter] = gradient_decomposition(model,wrapper,parameters,train_items)
            assert parameter_hash(parameters) == before_hash, "Diagnostic modified trainable weights"
            result.setdefault("weights_unchanged",{})[adapter] = True
        result["memory"] = memory_snapshot(torch.device("cuda"))
        result["seconds"] = time.time()-started
        result["status"] = "complete"
        atomic_json(OUT / "gpu_diagnostics.json",result)
    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


if __name__ == "__main__":
    main()
