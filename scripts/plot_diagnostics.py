"""Rebuild the five historical GQA figures from released scalar results and mean CKA matrices."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from feedback.graphics import (
    BODY,
    FAINT,
    INK,
    LIGHT,
    RULE,
    SAGE,
    STEEL,
    VIOLET,
    Plot,
    axes,
    chart,
    colorbar,
    curves,
    heat,
    load,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results"
REPORTS = ROOT / "reports"
PILOT = "training_loss_analysis/20261107T090208Z"
EXTRA = DATA / "feedback/history/diagnostic_inputs.json"
K1, K3, BASE = (STEEL, "circle", ()), (VIOLET, "square", (4, 2)), (BODY, "ring", (1.5, 1.5))
MODELS = ("untrained", "k1_trained", "k3_trained")
LORA = {
    "k1_native": "K=1 trained",
    "k3_native": "K=3 trained",
    "k3_one_third_all": "K=3, one-third strength",
    "k3_first_pass_only": "K=3, first pass only",
    "k3_extra_passes_only": "K=3, later passes only",
}


def read(name):
    with (DATA / name).open() as stream:
        return list(csv.DictReader(stream))


def rolling(name, width):
    values = [float(r["answer_nll"]) for r in read(f"training/{name}.csv")]
    return np.convolve(values, np.ones(width) / width, mode="valid")


def footer(p, a, b):
    p.line(7, p.h - 33, 497, p.h - 33, RULE, 0.6)
    p.text(7, p.h - 20, a, 8.2, BODY)
    p.text(7, p.h - 8, b, 8.2, BODY)
    p.save()


def pilot(out):
    p = Plot(out / "loss_curves", "GQA pilot losses across 10,000 training questions", height=382)
    p.c.setLineJoin(1)
    p.text(
        7,
        36,
        "Mean answer NLL including the end token. Lower is better. Each row uses the same scales and the same training order.",
        8.3,
        BODY,
    )
    p.text(7, 58, "Method", 9.2, INK, "b")
    for x, title, note in (
        (102, "(a)  Training NLL", "Trailing mean over 50 updates"),
        (325, "(b)  Development NLL", "Same 256 questions per checkpoint"),
    ):
        p.text(x, 58, title, 9.7, INK, "b")
        p.text(x, 71, note, 8.1, BODY)
        p.text(x + 168, 58, "Final", 8.6, INK, "b", "right")
    labels = ("SFT", "Naive", "Fixed gate", "Scalar gate", "LSTM gate")
    evaluation = read("dev_loss_256.csv")
    for j, (label, color) in enumerate(zip(labels, (BODY, STEEL, SAGE, VIOLET, INK), strict=True)):
        y = 83 + 51 * j
        p.text(7, y + 16, f"P{j}", 9.2, color, "b")
        p.text(7, y + 29, label, 8.5, BODY)
        run = f"pilot_P{j}"
        rows = [r for r in evaluation if r["run"] == run and r["questions"] == "256"]
        values = [float(r["answer_nll"]) for r in rows]
        steps = [int(r["samples_seen"]) // 8 for r in rows]
        for x, lo, hi, xs, ys in [
            (102, 0.4, 1.2, range(50, 1251), rolling(run, 50)),
            (325, 0.60, 0.72, steps, values),
        ]:
            train = x == 102
            if min(ys) < lo or max(ys) > hi or xs[-1] != 1250:
                raise ValueError("Unexpected pilot range")

            def u(i, x=x):
                return x + 135 * i / 1250

            def v(n, y=y, hi=hi, lo=lo):
                return y + 38 * (hi - n) / (hi - lo)

            for n in (lo, (lo + hi) / 2, hi):
                p.text(x - 5, v(n) + 2.4, format(n, ".1f" if train else ".2f"), 7.6, BODY, align="right")
                p.line(x, v(n), x + 135, v(n), LIGHT, 0.5)
            curves(
                p, u, v, [((color, None if train else "circle", ()), xs, ys)], width=0.66 if train else 1.15
            )
            p.text(x + 168, y + 22, f"{ys[-1]:.4f}", 8.25, color, "b", "right")
            if j == 4:
                for step in range(0, 1251, 250):
                    p.text(u(step), y + 50, str(step), 7.65, BODY, align="center")
    footer(
        p,
        "The horizontal axes count optimizer updates. Each update uses eight questions. The last column in each panel gives its final value.",
        "Training windows contain different questions. The development curves exclude the separate 1,000-question evaluation.",
    )


def cka_inputs(data):
    return {
        k: np.asarray(data["geometry"][k]["mean_patch_cka"])[1:, 1:].tolist()
        for k in ("pretrained", "k1_sft", "k3_sft")
    }


def geometry(out, matrices):
    p = Plot(out / "layer_cka", "Similarity between vision blocks", height=281)
    p.text(
        7,
        36,
        "Mean U-centered linear CKA over 128 training images. Both axes show block indices. Every path uses one pass.",
        8.3,
        BODY,
    )
    labels = ("Pretrained", "K=1 adapter", "K=3 adapter")
    cuts = np.argsort(np.diag(matrices["pretrained"], 1))[:2] + 1
    for j, (key, title) in enumerate(zip(("pretrained", "k1_sft", "k3_sft"), labels, strict=True)):
        matrix = np.asarray(matrices[key])
        if (
            matrix.shape != (24, 24)
            or not np.allclose(np.diag(matrix), 1)
            or not (0 <= matrix.min() <= matrix.max() <= 1)
        ):
            raise ValueError("Invalid CKA matrix")
        x, y, size = 22 + 166 * j, 68, 138
        p.text(x + size / 2, 56, f"({chr(97 + j)})  {title}", 9.7, INK, "b", "center")
        heat(p, x, y, size, size, matrix, 1)
        for n in (0, 4, 8, 12, 16, 20, 23):
            offset = (n + 0.5) * size / 24
            p.text(x + offset, y + size + 11, str(n), 7.7, BODY, align="center")
            p.text(x - 4, y + offset + 2.6, str(n), 7.7, BODY, align="right")
        for n in cuts:
            t = n * size / 24
            for c, w in ((INK, 0.9), ("#FFFFFF", 0.6)):
                p.line(x + t, y, x + t, y + size, c, w, (2, 2))
                p.line(x, y + t, x + size, y + t, c, w, (2, 2))
        a, b = x + size / 2, y + size / 2
        r = size / 6
        for dx, dy in ((0, 0), (r, r)):
            p.line(a + dx, b, a + dx, b + r, "#FFFFFF", 1.2)
            p.line(a, b + dy, a + r, b + dy, "#FFFFFF", 1.2)
    p.text(7, 237, "CKA", 8.5, INK, "b")
    p.text(36, 237, "0", 8.1, BODY)
    colorbar(p, 45, 237, 108)
    p.text(159, 237, "1", 8.1, BODY)
    p.text(
        497,
        237,
        "The white square marks the original shared window at blocks 12–15.",
        8.1,
        BODY,
        align="right",
    )
    footer(
        p,
        "Dashed lines mark the two weakest adjacent pairs in the pretrained model, between 9 and 10 and between 22 and 23.",
        "Darker cells indicate more similar patterns across image patches. The K=3 adapter is evaluated without its extra passes.",
    )


def lora_inputs(raw, counts):
    return {
        "nll": {k: raw["variants"][k]["answer_nll"] for k in LORA},
        "rank8": {c["scope"]: c["parameters"] for c in counts["configurations"] if c["rank"] == 8},
    }


def bars(p, x, y, title, note, rows, limit, *, reference=None):
    """Show a common zero and the exact value next to each horizontal bar."""
    p.text(x, y, title, 9.8, INK, "b")
    p.text(x, y + 13, note, 8.1, BODY)
    left = x + 99
    for i, (name, number, display, c) in enumerate(rows):
        t = y + 28 + 16 * i
        if not 0 <= number <= limit:
            raise ValueError("Out of bounds")
        p.text(x, t + 2.8, name, 8.1, BODY, limit=96)
        p.rect(left, t - 3, 92, 6, FAINT)
        p.rect(left, t - 3, 92 * number / limit, 6, c)
        p.text(x + 229, t + 2.8, display, 8.2, INK, "b", "right")
    if reference:
        s = left + 92 * reference / limit
        p.line(s, y + 21, s, y + 16 * len(rows) + 20, INK, 0.8, (2, 1.2))


def lora(out, summary, inputs):
    p = Plot(out / "diagnostic_figure", "LoRA strength, parameter counts and memory", height=325)
    p.text(
        7,
        36,
        "The first two rows use separately trained adapters. The remaining rows change LoRA use at inference with K=3 weights.",
        8.3,
        BODY,
    )
    nll = inputs["nll"]
    rows = [
        (label, nll[k], f"{nll[k]:.4f}", K1[0] if j == 0 else K3[0] if j == 1 else SAGE)
        for j, (k, label) in enumerate(LORA.items())
    ]
    bars(
        p,
        7,
        59,
        "(a)  Answer NLL",
        "Development set of 1,000 questions   ·   Lower is better",
        rows,
        0.85,
        reference=nll["k3_native"],
    )
    p.text(260, 59, "(b)  Difference from the trained K=3 path", 9.8, INK, "b")
    p.text(260, 72, "Paired 95% intervals from 2,000 image resamples", 8.1, BODY)

    def x(v):
        return 273 + (v + 0.05) * 475

    for v in [0, 0.1, 0.2, 0.3]:
        p.line(x(v), 79, x(v), 158, BODY if v == 0 else LIGHT, 0.6)
        p.text(x(v), 169, f"{v:.1f}", 7.65, BODY, align="center")
    for j, (key, row) in enumerate(zip(LORA, rows, strict=True)):
        d = summary["contrasts_vs_k3_native"][key]
        shift = d["difference_a_minus_b"]
        t = 87 + j * 16
        col = row[-1]
        lo, hi = map(x, d["ci95"])
        p.line(lo, t, hi, t, col, 1)
        p.point(x(shift), t, col, "square" if j == 1 else "circle", 2.3)
        p.text(490, t + 2.8, f"{shift:+.4f}".replace("-", "−") if j != 1 else "Ref.", 8.2, col, "b", "right")
    p.line(7, 181, 497, 181, RULE, 0.6)
    scopes = ("shared_attention", "shared_attention_mlp", "all_vision_attention", "all_vision_attention_mlp")
    names = ("Shared attention", "Shared attn. + MLP", "All attention", "All attn. + MLP")
    counts = [inputs["rank8"][k] / 1e6 for k in scopes]
    bars(
        p,
        7,
        199,
        "(c)  Trainable parameters",
        "Millions of parameters at rank 8",
        [(n, v, f"{v:.3f}", STEEL) for n, v in zip(names, counts, strict=True)],
        3.2,
    )
    mem = [
        summary["memory"][k]["memory"]["peak_reserved_gib"]
        for k in ("current", "shared_rank32", "all_blocks")
    ]
    bars(
        p,
        260,
        199,
        "(d)  Peak reserved memory",
        "GiB during backward   ·   Two single-question graphs",
        [
            (n, v, f"{v:.2f}", VIOLET)
            for n, v in zip(("Shared, rank 8", "Shared, rank 32", "All blocks, rank 8"), mem, strict=True)
        ],
        18,
        reference=16,
    )
    footer(
        p,
        "Rows in (a) and (b) correspond. The dashed lines mark the native K=3 loss in (a) and the 16 GiB allocator target in (d).",
        "The last three rows of (a) change LoRA use only at inference. The memory checks in (d) do not take optimizer steps.",
    )


def windows(out, summary):
    p = Plot(out / "window_sweep", "Window position and depth with frozen weights", height=403)
    p.key(7, "Native K=1", (BODY, None, (3, 2)))
    p.key(109, "Blocks 12–15", K3)
    p.key(210, "Blocks 12–19", (SAGE, "diamond", ()))
    p.key(310, "Other windows", K1)
    p.text(497, 36, "256 questions", 8.2, BODY, align="right")
    variants = summary["variants"]
    fixed = sorted(
        [variants[k] for k in summary["fixed_4layer_K3_ranking"]], key=lambda d: d["range_inclusive"]
    )
    names = ["–".join(map(str, r["range_inclusive"])) for r in fixed]
    native = variants["native"]["answer_nll"]
    u, v = axes(
        p,
        36,
        81,
        107,
        "(a)  Repeat four blocks at K=3",
        "NLL with 95% intervals   ·   32 block calls",
        (0.5, 1.0, 1.5, 2.0, 2.5),
        1,
        list(enumerate(names)),
        (-0.5, 5.5),
    )
    p.line(36, v(native), 237, v(native), BODY, 0.8, (3, 2))
    for j, r in enumerate(fixed):
        x = u(j)
        a, b = map(v, r["nll_ci95"])
        c, m, _ = K3 if j == 3 else K1
        p.line(x, a, x, b, c)
        for y in (a, b):
            p.line(x - 2.4, y, x + 2.4, y, c, 0.8)
        p.point(x, v(r["answer_nll"]), c, m, 2.3)
    u, v = axes(
        p,
        290,
        81,
        107,
        "(b)  Change window width or depth",
        "NLL   ·   Labels give total vision block calls",
        (0.5, 1.0, 1.5, 2.0),
        1,
        [(2, "K=2"), (3, "K=3")],
        (1.68, 3.32),
    )
    p.line(290, v(native), 491, v(native), BODY, 0.8, (3, 2))
    for style, keys in [
        (K3, ("current12_15_K2", "current12_15")),
        ((SAGE, "diamond", ()), ("wide12_19", "wide12_19_K3")),
    ]:
        values = [variants[k] for k in keys]
        curves(p, u, v, [(style, (2, 3), [r["answer_nll"] for r in values])])
        for r in values:
            left = r["K"] == 2
            p.text(
                u(r["K"]) + (-6 if left else 6),
                v(r["answer_nll"]) + 2.6,
                f"{r['block_executions']} calls",
                8.1,
                style[0],
                "b",
                "right" if left else "left",
            )
    p.line(7, 212, 497, 212, RULE, 0.6)
    u, v = axes(
        p,
        36,
        251,
        81,
        "(c)  Adjacent output similarity",
        "Mean CKA between blocks i and i + 1",
        (0, 0.25, 0.50, 0.75, 1),
        2,
        [(i, str(i)) for i in [0, 4, 8, 12, 16, 20, 22]],
        (0, 22),
    )
    series = [
        (s, range(23), summary["geometry"][k]["adjacent_mean"])
        for s, k in zip((BASE, K1, K3), ("pretrained", "k1_sft", "k3_sft"), strict=True)
    ]
    curves(p, u, v, series)
    for x, label, style in [(7, "Pretrained", BASE), (86, "K=1 adapter", K1), (170, "K=3 adapter", K3)]:
        p.key(x, label, style, 360)
    p.text(261, 230, "(d)  Four-block windows ranked by similarity", 9.8, INK, "b")
    p.text(261, 242, "Pretrained outputs   ·   K=3 losses from panel (a)", 8.2, BODY)
    pairs = []
    for name, r in zip(names, fixed, strict=True):
        k = "_".join(map(str, r["range_inclusive"]))
        pairs.append(
            (
                summary["geometry"]["pretrained"]["windows"][k]["within_output_coherence"],
                name,
                r["answer_nll"],
            )
        )
    p.rect(261, 249, 236, 15, FAINT)
    for x, label in ((267, "Blocks"), (395, "Mean CKA"), (491, "Answer NLL")):
        p.text(x, 260, label, 8.3, INK, "b", "left" if x == 267 else "right")
    for j, (score, label, nll) in enumerate(sorted(pairs, reverse=True)):
        y = 275 + j * 15.5
        c = VIOLET if label == "12–15" else BODY
        p.text(267, y, label, 8.5, c, "b")
        p.text(395, y, f"{score:.4f}", 8.5, c, align="right")
        p.text(491, y, f"{nll:.4f}", 8.5, c, align="right")
        p.line(261, y + 4.5, 497, y + 4.5, LIGHT, 0.4)
    footer(
        p,
        "NLL uses fixed pretrained weights on 256 development questions. Panel (a) resamples images 2,000 times. Lower NLL is better.",
        "Panel (c) compares one-pass features for 128 training images. The spread in (d) shows why similarity alone cannot select a window.",
    )


def gap_inputs(gpu):
    return {k: [gpu["variants"][f"{k}_K{t}"]["answer_nll_128"] for t in range(1, 4)] for k in MODELS}


def gap(out, summary, losses):
    p = Plot(out / "diagnostic_figure", "Naive recurrence with attention LoRA", height=503)
    p.c.setLineJoin(1)
    for x, style, label in [(7, BASE, "Pretrained"), (102, K1, "K=1 trained"), (202, K3, "K=3 trained")]:
        p.key(x, label, style)
    p.text(497, 36, "Blocks 12–15   ·   Rank 8   ·   Seed 42", 8.3, BODY, align="right")
    evaluation = read("evaluations.csv")
    acc, train = [], []
    runs = ("attention_k1", "attention_naive_k3")
    for style, run in zip((K1, K3), runs, strict=True):
        dev = [r for r in evaluation if r["run"] == run and r["split"] == "dev"]
        acc.append((style, [int(r["samples_seen"]) for r in dev], [float(r["accuracy"]) * 100 for r in dev]))
        train.append((style, range(4000, 100001, 8), rolling(run, 500)))
    chart(
        p, 36, 80, "(a)  Exact match (%)", "1,000 development questions by training budget", acc, end=100000
    )
    chart(p, 290, 80, "(b)  Training NLL", "Trailing 500-update mean by training budget", train, end=100000)
    for x, title, note, ticks, values in [
        (
            36,
            "(c)  Inference depth and NLL",
            "128 development questions   ·   Fixed weights",
            (0.4, 0.6, 0.8, 1, 1.2, 1.4),
            losses,
        ),
        (
            290,
            "(d)  Shared output RMS",
            "16 development questions   ·   Three passes",
            (0.6, 0.8, 1, 1.2),
            {k: summary["traces"][k + "_K3"]["shared_rms"] for k in MODELS},
        ),
    ]:
        prefix = "K=" if x == 36 else "Pass "
        u, v = axes(
            p, x, 212, 84, title, note, ticks, 1, [(i, prefix + str(i)) for i in range(1, 4)], (0.87, 3.13)
        )
        curves(p, u, v, [(s, (1, 2, 3), values[k]) for s, k in zip((BASE, K1, K3), MODELS, strict=True)])
    p.line(7, 319, 497, 319, RULE, 0.6)
    rows = []
    for key in ("1_2", "1_3", "2_3"):
        v = summary["gradient_pair_cosine_mean"][key]
        rows.append(("Passes " + key.replace("_", " and "), v, f"{v:.3f}", SAGE))
    bars(
        p,
        7,
        338,
        "(e)  Gradient cosine across passes",
        "Shared adapters   ·   Mean over 8 training questions",
        rows,
        1,
    )
    p.text(7, 425, "Higher values indicate more similar gradients.", 8.15, BODY)
    p.text(7, 439, "These eight questions describe a local effect.", 8.15, BODY)
    p.text(261, 338, "(f)  Exact match by question type", 9.8, INK, "b")
    p.text(261, 351, "2,000 test-dev questions   ·   K=1 minus K=3 (pp)", 8.1, BODY)
    by_type = {
        (r["run"], r["label"]): r
        for r in read("by_type.csv")
        if r["category"] == "structural" and r["split"] == "testdev"
    }
    p.line(417, 360, 417, 452, BODY, 0.7)
    for j, k in enumerate(("query", "verify", "logical", "choose", "compare")):
        a, b = (by_type[run, k] for run in runs)
        val = 100 * (float(a["accuracy"]) - float(b["accuracy"]))
        c = K1[0] if val > 0 else K3[0]
        y = 370 + 18 * j
        p.text(261, y, k.title(), 8.5, BODY)
        p.text(343, y, f"n={int(a['questions']):,}", 8, BODY, align="right")
        p.rect(417 + min(0, 13 * val), y - 6, 13 * abs(val), 6, c)
        p.text(497, y, f"{val:+.2f}".replace("-", "−"), 8.4, c, "b", "right")
    footer(
        p,
        "The top axes count training questions. The middle panels hold each adapter fixed and vary the number of block calls.",
        "The bottom panels are descriptive. A positive difference in (f) favors K=1. The two trained models saw the same 100,000 questions.",
    )


def collect():
    """Reduce the original local diagnostics to figures' missing numerical inputs."""
    l = REPORTS / "lora_diagnosis"
    return {
        "cka": cka_inputs(load(REPORTS / "window_diagnosis/results.json")),
        "gap": gap_inputs(load(REPORTS / "looping_gap/gpu_diagnostics.json")),
        "lora": lora_inputs(load(l / "results.json"), load(l / "scope_counts.json")),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/build/diagnostics")
    parser.add_argument(
        "--collect",
        action="store_true",
        help="Check or collect missing aggregate inputs from local raw diagnostics",
    )
    args = parser.parse_args()
    if args.collect:
        fresh = collect()
        if not EXTRA.exists():
            EXTRA.write_text(json.dumps(fresh, allow_nan=False, indent=2) + "\n")
        if fresh != load(EXTRA):
            raise ValueError("Released diagnostics have changed")
    values = load(EXTRA)
    pilot(args.output / PILOT)
    geometry(args.output / "window_diagnosis", values["cka"])
    windows(args.output / "window_diagnosis", load(REPORTS / "window_diagnosis/summary.json"))
    lora(args.output / "lora_diagnosis", load(REPORTS / "lora_diagnosis/summary.json"), values["lora"])
    gap(args.output / "looping_gap", load(REPORTS / "looping_gap/diagnostic_summary.json"), values["gap"])
