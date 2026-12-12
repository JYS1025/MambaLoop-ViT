"""Single-device optimizer-boundary training with reproducible light checkpoints."""

import json
import math
import os
import random
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch

from .gqa_data import make_loader, object_hash
from .parallel_backward import ParallelExampleBackward


def rng_state():
    array = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (array[0], torch.tensor(array[1].astype(np.int64)), *array[2:]),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }


def restore_rng(state):
    random.setstate(state["python"])
    array = state["numpy"]
    np.random.set_state((array[0], array[1].numpy().astype(np.uint32), *array[2:]))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


@contextmanager
def preserved_rng():
    state = rng_state()
    try:
        yield
    finally:
        restore_rng(state)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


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
        "rng": rng_state(),
    }
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def read_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1 or checkpoint["identity_hash"] != object_hash(
        checkpoint["identity"]
    ):
        raise ValueError("Unsupported or inconsistent checkpoint")
    return checkpoint


def restore_parameters(parameters, saved):
    if parameters.keys() != saved.keys():
        raise ValueError("Checkpoint trainable parameter names differ")
    with torch.no_grad():
        for name, parameter in parameters.items():
            if parameter.shape != saved[name].shape or parameter.dtype != saved[name].dtype:
                raise ValueError(f"Checkpoint parameter shape/dtype differs: {name}")
            parameter.copy_(saved[name].to(parameter.device))


def make_optimizer(parameters, config):
    grouped = {}
    for name, parameter in parameters.items():
        if name == "gate.logit":
            kind, lr = "scalar", config["scalar_lr"]
        elif name.startswith("gate."):
            kind, lr = "gate", config["gate_lr"]
        else:
            kind, lr = "lora", config["lora_lr"]
        decay = config["weight_decay"] if parameter.ndim > 1 else 0.0
        group = grouped.setdefault(
            (kind, decay), {"params": [], "lr": lr, "weight_decay": decay, "name": kind}
        )
        group["params"].append(parameter)
    return torch.optim.AdamW(list(grouped.values()), betas=tuple(config["betas"]))


def make_scheduler(optimizer, config, total_updates):
    warmup = math.ceil(config["warmup_ratio"] * total_updates)

    def factor(step):
        if step < warmup:
            return step / max(1, warmup)
        progress = (step - warmup) / max(1, total_updates - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train(
    model,
    parameters,
    dataset,
    config,
    output,
    identity,
    loss_function,
    *,
    device,
    resume=None,
    stop_after_updates=None,
    validate=None,
    evaluate_epoch=None,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output / "checkpoints"
    history_path = output / "training.jsonl"
    if not resume and (history_path.exists() or (checkpoint_dir / "latest.pt").exists()):
        raise FileExistsError("Existing training output; explicitly resume or choose a fresh directory")
    per_epoch = math.ceil(len(dataset) / config["gradient_accumulation"])
    total = per_epoch * config["epochs"]
    optimizer = make_optimizer(parameters, config)
    scheduler = make_scheduler(optimizer, config, total)
    state = {"step": 0, "epoch": 0, "next_sample": 0, "samples_seen": 0, "best_dev_accuracy": None}
    if resume:
        saved = read_checkpoint(resume)
        if saved["identity_hash"] != object_hash(identity):
            raise ValueError("Resume configuration, data, code, model or initial adapter differs")
        restore_parameters(parameters, saved["parameters"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        state = saved["state"]
        if not 0 <= state["epoch"] <= config["epochs"] or not 0 <= state["next_sample"] < len(dataset):
            raise ValueError("Invalid resume cursor")
        if state["step"] != state["epoch"] * per_epoch + math.ceil(
            state["next_sample"] / config["gradient_accumulation"]
        ):
            raise ValueError("Resume step and sample cursor disagree")
        if state["samples_seen"] != state["epoch"] * len(dataset) + state["next_sample"]:
            raise ValueError("Resume sample count and cursor disagree")
        restore_rng(saved["rng"])
        if history_path.exists():
            lines = [line for line in history_path.read_text().splitlines() if line.strip()]
            rows = []
            for index, line in enumerate(lines):
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    if index != len(lines) - 1:
                        raise
                    # A process can die while writing its last progress line;
                    # the atomic checkpoint, not that line, owns the cursor.
            history_path.write_text("".join(json.dumps(r) + "\n" for r in rows if r["step"] <= state["step"]))

    def save(*, best=False):
        save_checkpoint(checkpoint_dir / "latest.pt", parameters, optimizer, scheduler, dict(state), identity)
        save_checkpoint(
            checkpoint_dir / f"step_{state['step']:06d}.pt",
            parameters,
            optimizer,
            scheduler,
            dict(state),
            identity,
        )
        if best:
            save_checkpoint(
                checkpoint_dir / "best.pt", parameters, optimizer, scheduler, dict(state), identity
            )
        keep = config.get("keep_checkpoints", 3)
        for path in sorted(checkpoint_dir.glob("step_*.pt"))[:-keep]:
            path.unlink()

    if not resume:
        save()
    if stop_after_updates is not None and state["step"] >= stop_after_updates:
        return {
            **state,
            "status": "complete" if state["epoch"] >= config["epochs"] else "stopped",
            "seconds_this_session": 0.0,
        }
    model.train()
    started = time.perf_counter()
    with (
        history_path.open("a") as log,
        (
            ParallelExampleBackward(model, parameters)
            if config.get("parallel_examples", 1) == 2
            else nullcontext(None)
        ) as parallel,
    ):
        while state["epoch"] < config["epochs"]:
            epoch, cursor = state["epoch"], state["next_sample"]
            loader = make_loader(dataset, config, epoch=epoch, start=cursor)
            iterator = iter(loader)
            try:
                while cursor < len(dataset):
                    window = min(config["gradient_accumulation"], len(dataset) - cursor)
                    optimizer.zero_grad(set_to_none=True)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    start = time.perf_counter()
                    ids, losses, profiles = [], [], []
                    lrs = [g["lr"] for g in optimizer.param_groups]
                    if parallel is None:
                        for _ in range(window):
                            item = next(iterator)
                            loss = loss_function(item)
                            if loss.ndim or not torch.isfinite(loss):
                                raise FloatingPointError("Task loss must be a finite scalar")
                            (loss / window).backward()
                            ids.append(item["id"])
                            losses.append(float(loss.detach()))
                            if "profile" in item:
                                profiles.append(item["profile"])
                    else:
                        items = [next(iterator) for _ in range(window)]
                        values = parallel.backward(items, loss_function)
                        if not torch.isfinite(values).all():
                            raise FloatingPointError("Task loss must be finite for every example")
                        ids = [item["id"] for item in items]
                        losses = values.tolist()
                        profiles = [item["profile"] for item in items if "profile" in item]
                    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
                        raise AssertionError("A frozen parameter received a gradient")
                    if any(p.grad is None for p in parameters.values()):
                        raise AssertionError("A trainable parameter is disconnected from the task loss")
                    norm = torch.nn.utils.clip_grad_norm_(
                        parameters.values(), config["gradient_clip"], error_if_nonfinite=True
                    )
                    if norm <= 0:
                        raise AssertionError("Zero task gradient")
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    cursor += window
                    state.update(
                        step=state["step"] + 1,
                        epoch=epoch + int(cursor == len(dataset)),
                        next_sample=0 if cursor == len(dataset) else cursor,
                        samples_seen=state["samples_seen"] + window,
                    )
                    row = {
                        **state,
                        "source_epoch": epoch,
                        "sample_ids": ids,
                        "input_profiles": profiles,
                        "answer_nll": sum(losses) / window,
                        "gradient_norm_before_clip": float(norm),
                        "learning_rates": lrs,
                        "seconds": time.perf_counter() - start,
                    }
                    log.write(json.dumps(row) + "\n")
                    log.flush()
                    print(json.dumps(row), flush=True)
                    best = False
                    if validate and config["eval_interval"] and state["step"] % config["eval_interval"] == 0:
                        with preserved_rng():
                            validate(dict(state))
                        model.train()
                    accuracy_milestone = state["samples_seen"] in config.get("dev_accuracy_samples_seen", [])
                    if (cursor == len(dataset) or accuracy_milestone) and evaluate_epoch:
                        with preserved_rng():
                            metrics = evaluate_epoch(dict(state))
                        accuracy = metrics.get("accuracy")
                        if accuracy is not None and (
                            state["best_dev_accuracy"] is None or accuracy > state["best_dev_accuracy"]
                        ):
                            state["best_dev_accuracy"] = accuracy
                            best = True
                        model.train()
                    stopping = stop_after_updates is not None and state["step"] >= stop_after_updates
                    if (
                        stopping
                        or cursor == len(dataset)
                        or accuracy_milestone
                        or state["step"] % config["save_interval"] == 0
                    ):
                        save(best=best)
                        if accuracy_milestone:
                            milestone = checkpoint_dir / f"samples_{state['samples_seen']:07d}.pt"
                            temporary = milestone.with_suffix(".pt.tmp")
                            temporary.unlink(missing_ok=True)
                            os.link(checkpoint_dir / "latest.pt", temporary)
                            os.replace(temporary, milestone)
                    if stopping:
                        return {
                            **state,
                            "status": "complete" if state["epoch"] >= config["epochs"] else "stopped",
                            "seconds_this_session": time.perf_counter() - started,
                        }
            finally:
                del iterator, loader
    return {**state, "status": "complete", "seconds_this_session": time.perf_counter() - started}
