"""Validate actual Qwen and official Mamba-2 kernels before committing to longer training."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.feedback.data import configuration, records
from experiments.feedback.evaluate import stamp
from experiments.feedback.runtime import Questions, cuda_batch, load
from looped_vision.trainer import atomic_json
from looped_vision.training import memory_snapshot

from .model import ARMS, METHODS, finish, propose
from .train import END, FIELDS, ROOT, build, head_info, identity, train_one, update


def recurrent_reference(block, inputs):
    """Slow, independent scalar-time recurrence for the configured single-group SSD.

    This numerical oracle is used only in tests. The experiment uses the upstream layers.
    """
    n, length, _ = inputs.shape
    z, projected, dt = block.in_proj(inputs).split([256, 384, 4], -1)
    convolved = block.conv1d(projected.transpose(1, 2))[..., :length].transpose(1, 2)
    x, b, c = F.silu(convolved).split([256, 64, 64], -1)
    x = x.reshape(n, length, 4, 64)
    dt = F.softplus(dt + block.dt_bias)
    a = -torch.exp(block.A_log.float())
    state = inputs.new_zeros(n, 4, 64, 64)
    outputs = []
    for i in range(length):
        dt_i = dt[:, i, :, None, None]
        decay = torch.exp(a[None, :, None, None] * dt_i)
        state = decay * state + dt_i * x[:, i, :, :, None] * b[:, i, None, None, :]
        outputs.append((state * c[:, i, None, None, :]).sum(-1) + x[:, i] * block.D[None, :, None])
    y = torch.stack(outputs, 1).reshape(n, length, -1)

    def normalize(v):
        return v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-5) * block.norm.weight

    h = normalize(y) * F.silu(z) if block.norm_before_gate else normalize(y * F.silu(z))
    return block.out_proj(h)


def gradient_check(scan, inputs):
    """Compare the fused SSD backward with normal autograd on the explicit recurrence."""
    params = {"input": inputs, **dict(scan.named_parameters())}
    weights = torch.randn(len(inputs), inputs.shape[1], 256, device=inputs.device)
    actual = torch.autograd.grad(scan(inputs), tuple(params.values()), grad_outputs=weights)
    left = recurrent_reference(scan.left, inputs)
    right = recurrent_reference(scan.right, inputs.flip(1)).flip(1)
    expected = torch.autograd.grad(torch.cat([left, right], -1), tuple(params.values()), grad_outputs=weights)
    errors = {}
    for key, a, b in zip(params, actual, expected, strict=True):
        error = float((a - b).norm() / b.norm().clamp_min(1e-7))
        if not (0 <= error < 1e-3):
            raise AssertionError(f"Inconsistent gradient in {key}: relative L2 {error}")
        errors[key] = error
    return errors


def scan_checks(head, kind):
    scan = head.accept.scan
    # A non-multiple of the SSD chunk length tests both padding and state transfer.
    x = torch.randn(2, 143, 128, device="cuda")
    with torch.no_grad():
        both = scan(x)
        separate = torch.cat([scan(row[None]) for row in x])
        torch.testing.assert_close(both, separate, atol=3e-5, rtol=1e-4)
        changed = x.clone()
        changed[1].zero_()
        torch.testing.assert_close(scan(changed)[0], both[0], atol=0, rtol=0)
        version = scan(x)
        torch.testing.assert_close(version, both, atol=0, rtol=0)
        err = 0.0
        if kind == "bimamba":
            left = recurrent_reference(scan.left, x)
            right = recurrent_reference(scan.right, x.flip(1)).flip(1)
            ref = torch.cat([left, right], -1)
            torch.testing.assert_close(both, ref, atol=3e-5, rtol=1e-4)
            err = float((both - ref).abs().max())
    # The derivative of the left scan can see the past and the reversed scan the future.
    x = x[:1].clone().requires_grad_(True)
    out = scan(x)
    grad_f = torch.autograd.grad(out[0, 70, :128].square().sum(), x, retain_graph=True)[0]
    grad_b = torch.autograd.grad(out[0, 70, 128:].square().sum(), x)[0]
    if grad_f[:, 71:].abs().max() > 1e-6 or grad_b[:, :70].abs().max() > 1e-6:
        raise AssertionError("Directional causality failed")
    left_norm = float(grad_f[:, :70].norm())
    right_norm = float(grad_b[:, 71:].norm())
    if kind == "bimamba":
        if not left_norm > 0 or not right_norm > 0:
            raise AssertionError("Missing context dependency")
    elif left_norm or right_norm:
        raise AssertionError("MLP mixed positions")
    return {
        "isolated": True,
        "repeatable": True,
        "batch_max": float((both - separate).abs().max()),
        "reference_max": err,
        "context_gradients": [left_norm, right_norm],
        "gradient_relative_l2": gradient_check(scan, x) if kind == "bimamba" else {},
    }


def check(args):
    cfg = configuration()
    rows = records(cfg, "train")[:END]
    with load(cfg, train=True) as (engine, proc, base, audit):
        ds = Questions(rows, proc, base, train=True)
        sample = ds[0]
        grid = sample["profile"]["image_grid_thw"][0]
        data = cuda_batch(sample["full"])
        seen = engine.observe(data["pixel_values"], grid)
        with torch.no_grad():
            exact = engine.model.model.visual(
                data["pixel_values"], grid_thw=data["image_grid_thw"], return_dict=True
            ).pooler_output
            torch.testing.assert_close(finish(engine, seen, seen.first), exact, rtol=0, atol=0)
        results = {}
        for kind in METHODS:
            stamp("preflight", kind)
            heads, optim = build(engine, cfg, kind)
            ident = identity(kind, cfg, rows, audit, heads["loop"])
            scans = scan_checks(heads["loop"], kind)
            with torch.no_grad():
                for arm in ARMS:
                    out = propose(engine, seen, sample["question_ids"].cuda(), grid, heads[arm], arm)
                    torch.testing.assert_close(out.state(), seen.first, rtol=0, atol=0)
                    torch.testing.assert_close(finish(engine, seen, out.state()), exact, rtol=0, atol=0)
                    torch.testing.assert_close(out.gate, torch.full_like(out.gate, -2.0).sigmoid())
            stamp("exact", kind, scans)
            history = []
            trial = {**cfg, "batch": 1}
            for n in range(8):
                for opt in optim.values():
                    opt.zero_grad(set_to_none=True)
                stats = train_one(engine, heads, sample, trial)
                norms = update(heads, optim, cfg["lr"], trial)
                stat = {
                    arm: {**dict(zip(FIELDS, stats[j].tolist(), strict=True)), **norms[arm]}
                    for j, arm in enumerate(ARMS)
                }
                history.append(stat)
            for arm in ARMS:
                final = head_info(heads[arm])
                for side in ("left", "right"):
                    if (
                        final[side + "_sha256"] == ident[side + "_sha256"]
                        or max(r[arm][side + "_grad"] for r in history) <= 0
                    ):
                        raise AssertionError("No gate training signal")
                if history[-1][arm]["nll"] >= history[0][arm]["nll"]:
                    raise AssertionError("One-example fit did not lower answer loss")
                if any(not 0 <= r[arm]["gate_min"] <= r[arm]["gate_max"] <= 1 for r in history):
                    raise AssertionError("Invalid gates")
            results[kind] = {"identity": ident, "scan_checks": scans, "zero_exact": True, "fit": history}
            stamp("preflight complete", kind, ident["parameters"], history[-1]["loop"]["nll"])
        if len({r["identity"]["common_sha256"] for r in results.values()}) != 1:
            raise ValueError("Shared initialization failed")
        audit["memory"] = memory_snapshot(torch.device("cuda"))
    atomic_json(args.output, {"methods": results, "audit": audit})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "preflight.json")
    check(p.parse_args())
