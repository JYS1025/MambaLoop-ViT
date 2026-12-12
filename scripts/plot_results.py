"""Render the release figures without loading a model or GQA data."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results"
SERIES = [
    ("pissa_k1", "SFT  K=1", "#314765", "o"),
    ("pissa_naive_k2", "Naive  K=2", "#c25518", "v"),
    ("pissa_gru_k2", "GRU  K=2", "#008377", "D"),
    ("pissa_gru_k3", "GRU  K=3", "#7d48b1", "s"),
]


def layout(title, subtitle):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "text.color": "#17263b",
            "axes.labelcolor": "#415067",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#bbc6d2",
            "xtick.color": "#415067",
            "ytick.color": "#415067",
            "ytick.major.size": 0,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    fig.subplots_adjust(left=0.065, right=0.972, top=0.68, bottom=0.15, wspace=0.21)
    fig.text(0.05, 0.91, title, fontsize=18, weight="bold")
    fig.text(0.05, 0.85, subtitle, fontsize=11, color="#415067")
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe6ef", linewidth=0.85)
    return fig, axes


def save(fig, ax, path):
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.043, 0.84),
        ncol=4,
        borderaxespad=0.2,
        frameon=False,
        fontsize=10.5,
    )
    fig.savefig(ROOT / path, dpi=180, facecolor="white")
    plt.close(fig)


def curves():
    with (ROOT / "evaluations.csv").open() as stream:
        data = list(csv.DictReader(stream))
    fig, axes = layout(
        "GQA development results across training",
        "Qwen3.5-2B   /   PiSSA vision adapters   /   1,000 questions on 930 images   /   seed 42",
    )
    for ax, metric, title, factor in zip(
        axes, ("accuracy", "answer_nll"), ("Exact match (%)", "Answer NLL"), (100, 1), strict=True
    ):
        for name, label, color, marker in SERIES:
            selected = [r for r in data if r["run"] == name and r["split"] == "dev"]
            x = [int(r["samples_seen"]) / 1000 for r in selected]
            y = [factor * float(r[metric]) for r in selected]
            ax.plot(
                x,
                y,
                color=color,
                label=label,
                marker=marker,
                lw=2,
                markersize=5.8,
                markeredgecolor="white",
                markeredgewidth=0.7,
            )
        ax.set_xticks([5, 10, 30, 50, 75, 100])
        ax.set_xlim(2, 103)
        ax.set_xlabel("Training examples (thousands)", labelpad=8)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=10)
    save(fig, axes[0], "development.png")


def gate_histograms():
    fig, (left, right) = layout(
        "How much of the second pass survives the gate?",
        "GRU K=2 at 100K   /   481,152 visual tokens   /   both gates evaluated on the same trained features",
    )
    with np.load(ROOT / "gate_k2/token_gates.npz", allow_pickle=False) as arrays:
        bins = np.linspace(10.5, 12.8, 75)
        for name, label, color in (
            ("initial_on_trained_features", "Initial gate", "#7d48b1"),
            ("learned", "Trained gate", "#008377"),
        ):
            x = 100 * arrays[name]
            left.hist(
                x,
                bins=bins,
                weights=np.full(len(x), 100 / len(x)),
                color=color,
                label=label,
                alpha=0.80,
                histtype="stepfilled",
            )
    left.set_title("Share of tokens per bin (%)", loc="left", fontsize=12, fontweight="bold", pad=10)
    left.set_xlabel("Gate value (%)", labelpad=8)
    with (ROOT / "gate_k2/per_image.csv").open() as stream:
        updates = [float(r["actual_update_over_hidden"]) * 100 for r in csv.DictReader(stream)]
    right.hist(updates, bins=28, color="#314765", rwidth=0.97)
    right.set_title("Image count", loc="left", fontsize=12, fontweight="bold", pad=10)
    right.set_xlabel("Update norm / previous hidden-state norm (%)", labelpad=8)
    save(fig, left, "gate_k2/distribution.png")


if __name__ == "__main__":
    curves()
    gate_histograms()
