"""Render the 100K development curves and gate distributions without a model or GQA."""

import csv
from pathlib import Path

import numpy as np
from feedback.graphics import BODY, SAGE, STEEL, VIOLET, Plot, axes, chart

ROOT = Path(__file__).resolve().parents[1] / "results"
SERIES = [
    ("pissa_k1", "SFT  K=1", (BODY, "circle", ())),
    ("pissa_naive_k2", "Naive  K=2", (STEEL, "square", (4, 2))),
    ("pissa_gru_k2", "GRU  K=2", (SAGE, "diamond", ())),
    ("pissa_gru_k3", "GRU  K=3", (VIOLET, "ring", (1.8, 1.5))),
]


def curves():
    with (ROOT / "evaluations.csv").open() as stream:
        data = list(csv.DictReader(stream))
    p = Plot(ROOT / "development", "Development results across training", height=220)
    for x, (_, label, style) in zip((7, 94, 192, 285), SERIES, strict=True):
        p.key(x, label, style)
    p.text(497, 36, "PiSSA   ·   Seed 42", 8.4, BODY, align="right")
    for x, metric, title, note, factor in [
        (36, "accuracy", "(a)  Exact match (%)", "Higher is better", 100),
        (290, "answer_nll", "(b)  Answer NLL", "Lower is better", 1),
    ]:
        series = []
        for name, _, style in SERIES:
            selected = [r for r in data if r["run"] == name and r["split"] == "dev"]
            xs = [int(r["samples_seen"]) for r in selected]
            ys = [factor * float(r[metric]) for r in selected]
            series.append((style, xs, ys))
        chart(p, x, 80, title, note, series, end=100000, h=100)
    p.text(
        7,
        211,
        "Training checkpoints at 5k, 10k, 30k, 50k and 100k examples. Each uses the same 1,000 questions on 930 images.",
        8.3,
        BODY,
    )
    p.save()


def gate_histograms():
    d = ROOT / "gate_k2"
    p = Plot(d / "distribution", "GRU gates and the size of the accepted update", height=224)
    for x, label, color in [(7, "Initial gate", VIOLET), (95, "Trained gate", SAGE)]:
        p.rect(x, 29, 13, 7, color)
        p.text(x + 18, 36, label)
    p.text(497, 36, "GRU  K=2   ·   100k training examples", 8.4, BODY, align="right")

    def bars(u, v, counts, edges, color):
        for a, b, count in zip(edges[:-1], edges[1:], counts, strict=True):
            p.rect(u(a), v(count), u(b) - u(a), v(0) - v(count), color)

    u, v = axes(
        p,
        36,
        80,
        100,
        "(a)  Share of tokens per bin (%)",
        "Gate value (%)",
        range(0, 61, 15),
        0,
        [(x, str(x)) for x in np.arange(10.5, 12.6, 0.5)],
        (10.5, 12.8),
    )
    with np.load(d / "token_gates.npz", allow_pickle=False) as arrays:
        for key, color in [("initial_on_trained_features", VIOLET), ("learned", SAGE)]:
            values = 100 * arrays[key]
            count, edges = np.histogram(values, bins=np.linspace(10.5, 12.8, 75))
            if count.sum() != len(values) or 100 * count.max() / len(values) > 60:
                raise ValueError("Gate histogram exceeds displayed range")
            bars(u, v, 100 * count / len(values), edges, color)
    with (d / "per_image.csv").open() as stream:
        updates = [float(r["actual_update_over_hidden"]) * 100 for r in csv.DictReader(stream)]
    count, edges = np.histogram(updates, bins=28)
    if count.max() > 100 or edges[0] < 7 or edges[-1] > 11.5:
        raise ValueError("Update histogram exceeds displayed range")
    u, v = axes(
        p,
        290,
        80,
        100,
        "(b)  Image count",
        "Update norm / first-pass state norm (%)",
        range(0, 101, 25),
        0,
        [(i, str(i)) for i in range(7, 12)],
        (7, 11.5),
    )
    bars(u, v, count, edges, STEEL)
    p.text(
        7,
        210,
        "The two gates receive the same trained features on 481,152 visual tokens. Panel (b) uses the trained gate on 930 images.",
        8.2,
        BODY,
    )
    p.save()


if __name__ == "__main__":
    curves()
    gate_histograms()
