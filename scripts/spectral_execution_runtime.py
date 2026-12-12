"""Audited execution changes around the unchanged spectral reference experiment."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from looped_vision.gqa_data import file_hash, object_hash
from looped_vision.parallel_backward import ParallelExampleBackward


class OrderedParallelBackward(ParallelExampleBackward):
    """Keep reference per-example arithmetic and original gradient-addition order."""

    def __init__(self, model, parameters, workers=2):
        if workers not in {2, 3}:
            raise ValueError("Only explicitly validated two/three-stream execution is supported")
        super().__init__(model, parameters)
        if workers != 2:
            self.pool.shutdown(wait=True)
            self.pool = ThreadPoolExecutor(max_workers=workers)


def checked_plan(path):
    plan = json.loads(Path(path).read_text())
    if plan.get("format_version") != 1 or plan.get("validated") is not True:
        raise ValueError("A completed exact numerical validation is required")
    if plan.get("workers") not in {1, 2, 3} or type(plan.get("cache_nf4")) is not bool:
        raise ValueError("Invalid execution policy")
    for name, expected in plan["implementation_sha256"].items():
        if file_hash(name) != expected:
            raise ValueError(f"Validated execution implementation changed: {name}")
    if file_hash(plan["validation"]) != plan["validation_sha256"]:
        raise ValueError("Validation evidence changed")
    validation = json.loads(Path(plan["validation"]).read_text())
    if validation.get("status") != "complete":
        raise ValueError("Validation did not complete")
    for case in ["primary", "k1"]:
        if not validation["cases"][case][plan["selected"]]["accepted"]:
            raise ValueError("Execution policy did not pass both matched conditions")
    return plan


def install_worker(plan_path):
    """Keep checkpoint reference identity; record actual execution separately.

    The reference config defines the mathematical experiment. Only graph overlap
    and immutable NF4 dequantization memoization change. Every new checkpoint also
    records the validated execution plan so this override is explicit on reload.
    """
    from experiments.window_spectral import cli
    from looped_vision import trainer
    from looped_vision.frozen_nf4_cache import frozen_nf4_backward_cache

    path = Path(plan_path).resolve()
    plan = checked_plan(path)
    plan_hash = file_hash(path)
    original_train = cli.train
    execution = {
        "plan": str(path),
        "plan_sha256": plan_hash,
        "workers": plan["workers"],
        "cache_nf4": plan["cache_nf4"],
        "microbatch": 1,
        "gradient_accumulation": 8,
        "reference_identity_preserved": True,
        "validation": "Bitwise loss, gradient, parameters, AdamW state, RNG; same dev predictions/NLL",
    }

    def save_checkpoint(path, parameters, optimizer, scheduler, state, identity):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        payload = {
            "format_version": 1,
            "identity": identity,
            "identity_hash": object_hash(identity),
            "parameters": {n: p.detach().cpu().clone() for n, p in parameters.items()},
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "state": state,
            "rng": trainer.rng_state(),
            "execution_policy": execution,
        }
        with temporary.open("wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)

    trainer.save_checkpoint = save_checkpoint
    trainer.ParallelExampleBackward = lambda model, parameters: OrderedParallelBackward(
        model, parameters, workers=plan["workers"]
    )

    def accelerated_train(model, parameters, dataset, config, output, identity, loss_function, **kwargs):
        if config["gradient_accumulation"] != 8 or config["parallel_examples"] != 1:
            raise ValueError("Expected the validated microbatch-one reference experiment")
        if identity["family"] != "window_spectral_v1":
            raise ValueError("This plan only applies to the spectral experiment family")
        checked_plan(path)
        actual = {**config, "parallel_examples": 2 if plan["workers"] > 1 else 1}
        destination = Path(output)
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / "execution_history.jsonl").open("a") as stream:
            stream.write(json.dumps({**execution, "resume": str(kwargs.get("resume"))}) + "\n")
        print(json.dumps({"execution_policy": execution}), flush=True)
        with frozen_nf4_backward_cache(model, enabled=plan["cache_nf4"]):
            return original_train(
                model, parameters, dataset, actual, output, identity, loss_function, **kwargs
            )

    cli.train = accelerated_train
    return cli
