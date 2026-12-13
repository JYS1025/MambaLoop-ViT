"""Training curves, gate maps and paired effects for the candidate acceptance heads."""

import argparse
from pathlib import Path

import numpy as np
from graphics import BODY, DIRECT, INK, LIGHT, LOOP, RULE, STEEL, Plot, chart, colorbar, heat, load
from plots import bins, effect_plot, trace

ROOT = Path(__file__).resolve().parents[2]
HEADS = ("mlp_direct", "mlp_loop", "bimamba_direct", "bimamba_loop")
LABELS = ("MLP Direct", "MLP Loop", "Bi-Mamba Direct", "Bi-Mamba Loop")
STYLES = ((BODY, "ring", (4, 2)), (STEEL, "diamond", ()), DIRECT, LOOP)


def training(folder, output):
    p = Plot(output / "training", "Training the proposal and acceptance gates")
    for x, label, style in zip((7, 112, 213, 358), LABELS, STYLES, strict=True):
        p.key(x, label, style)
    runs = [trace(folder / kind, 24000) for kind in ("mlp", "bimamba")]

    def series(metric, count, scale=1):
        centers = range(count * 4, 24000, count * 8)
        ys = [scale * bins(rows, path, metric, count) for rows in runs for path in ("direct", "loop")]
        return [(style, centers, y) for style, y in zip(STYLES, ys, strict=True)]

    nll = series("nll", 200)
    gap = [(nll[j][0], nll[j][1], nll[j][2] - nll[j - 1][2]) for j in (1, 3)]
    for x, y, data, title, note in [
        (36, 80, nll, "(a)  Training loss", "Mean answer NLL per question"),
        (290, 80, gap, "(b)  Loop minus Direct NLL", "Negative favors Loop for the same gate type"),
        (36, 217, series("gate", 50), "(c)  Mean acceptance", "Zero retains the first-pass state"),
        (
            290,
            217,
            series("accepted_relative", 50, 100),
            "(d)  Accepted change (%)",
            "Relative to the first-pass patch norm",
        ),
    ]:
        chart(p, x, y, title, note, data, zero=data is not nll, end=24000)
    p.line(7, 321, 497, 321, RULE, 0.6)
    p.text(
        7,
        334,
        "The horizontal axes count training questions per head. Each method sees the same questions in the same order.",
        8.2,
        BODY,
    )
    p.text(
        7,
        346,
        "Bins contain 1,600 questions in (a) and (b) and 400 in (c) and (d). The two curves in (b) show paired differences.",
        8.2,
        BODY,
    )
    p.save()


def maps(folder, output):
    items = load(folder / "dev/maps.json")
    if len(items) != 4:
        raise ValueError("Require first four development examples")
    p = Plot(output / "acceptance", "Patch acceptance after candidate generation", height=386)
    p.text(
        7,
        36,
        "First four development questions. All maps share an absolute scale. Numbers give the patch mean and standard deviation.",
        8.2,
        BODY,
    )
    for c, name in enumerate(LABELS):
        p.text(108 + 110 * c, 54, name, 9.2, INK, "b", "center")
    for i, entry in enumerate(items):
        y = 64 + 74 * i
        p.text(7, y + 25, f"Image {i + 1}", 8.6, INK, "b")
        p.text(7, y + 38, entry["image_id"], 7.9, BODY)
        for j, key in enumerate(HEADS):
            values = np.asarray(entry["maps"][key])
            x = 108 + 110 * j
            heat(p, x - 50, y, 100, 51, values, 1.0)
            p.text(x, y + 62, f"{values.mean():.5f}  ±  {values.std():.5f}", 8.1, BODY, align="center")
        p.line(7, y + 68, 497, y + 68, LIGHT, 0.5)
    p.text(7, 373, "0   Keep H", 8.6, INK, "b")
    colorbar(p, 55, 373, 123)
    p.text(185, 373, "1   Accept C", 8.6, INK, "b")
    p.text(497, 373, "Each scalar scales all channels of one patch.", 8.2, BODY, align="right")
    p.save()


def effects(data, output):
    def row(key, label, color):
        return label, "", color, data["comparisons"]["bimamba_loop_minus_" + key]

    primary = [row("bimamba_direct", LABELS[2], DIRECT[0]), row("mlp_loop", LABELS[1], STEEL)]
    context = [
        row("base", "Frozen K=1", BODY),
        row("direct", "Earlier Direct", DIRECT[0]),
        row("loop", "Earlier Loop", LOOP[0]),
    ]
    sample = f"{data['questions']:,} questions on {data['images']:,} images"
    effect_plot(
        output / "effects",
        [
            ("Primary comparisons", sample, primary),
            ("Other references", "Same sample   ·   Seed 42", context),
        ],
        "Bi-Mamba Loop relative to each control",
        "Each point shows Bi-Mamba Loop minus the named control. Bars give paired 95% intervals from 5,000 image resamples.",
        "Row 1 compares two passes with one. Row 2 compares gate types at the same depth. Each head was trained separately.",
        "Accuracy differences are in percentage points. Intervals reflect image sampling at fixed weights. Earlier heads gate the proposal.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "results/bimamba")
    parser.add_argument("--output", type=Path, default=ROOT / "results/bimamba")
    args = parser.parse_args()
    training(args.data, args.output)
    maps(args.data, args.output)
    reserve = args.data / "reserve/summary.json"
    if reserve.exists():
        effects(load(reserve), args.output)
