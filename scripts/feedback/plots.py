"""Render the feedback study from the frozen release tables."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from graphics import (
    BASE,
    BODY,
    DIRECT,
    FAINT,
    GAP,
    INK,
    LIGHT,
    LOOP,
    RULE,
    STEEL,
    VIOLET,
    Plot,
    chart,
    colorbar,
    heat,
    load,
)


def trace(folder, stop):
    rows = [json.loads(v) for v in (folder / "updates.jsonl").read_text().splitlines()]
    if [row["seen"] for row in rows] != list(range(8, stop + 1, 8)):
        raise ValueError(f"Incomplete or unordered training trace in {folder}")
    return rows


def bins(rows, arm, metric, count):
    """Average non-overlapping bins of optimizer updates (eight questions per update)."""
    return np.reshape([r[arm][metric] for r in rows], (-1, count)).mean(1)


def training(d, out):
    p = Plot(out / "training", "Question-guided corrections during training")
    dev = load(d / "dev/summary.json")
    rows = trace(d / "run", 32000)
    for x, name, style in [(7, "Frozen K=1", BASE), (89, "Direct", DIRECT), (153, "Loop", LOOP)]:
        p.key(x, name, style)
    p.text(497, 36, f"Shared checkpoint at {dev['selected'] // 1000}k questions", 8.4, BODY, align="right")
    xs = sorted(map(int, dev["losses"]))
    data = [
        (style, xs, [dev["losses"][str(j)][k] for j in xs])
        for k, style in [("base", BASE), ("direct", DIRECT), ("loop", LOOP)]
    ]
    chart(
        p, 36, 80, "(a)  Validation loss", "Mean answer NLL on 1,000 questions", data, chosen=dev["selected"]
    )
    gap = np.reshape([r["loop"]["nll"] - r["direct"]["nll"] for r in rows], (-1, 200)).mean(1)
    chart(
        p,
        290,
        80,
        "(b)  Training loss difference",
        "Loop minus Direct NLL  ·  Negative favors Loop",
        [(GAP, range(800, 32000, 1600), gap)],
        zero=True,
    )
    for x, metric, title, unit, factor in [
        (36, "gate_std", "(c)  Within-image gate variation", "Mean standard deviation across patches", 1),
        (
            290,
            "delta_rms",
            "(d)  Relative correction size (%)",
            "RMS relative to the state being corrected",
            100,
        ),
    ]:
        series = [
            (style, range(200, 32000, 400), factor * bins(rows, k, metric, 50))
            for k, style in [("direct", DIRECT), ("loop", LOOP)]
        ]
        chart(p, x, 217, title, unit, series, zero=True)
    p.line(7, 321, 497, 321, RULE, 0.6)
    p.text(
        7,
        334,
        "The horizontal axes count extra training questions per method. Both methods see the same questions in the same order.",
        8.2,
        BODY,
    )
    p.text(
        7,
        346,
        "Points average 1,600 questions in (b) and 400 in (c) and (d). The vertical line in (a) marks the selected checkpoint.",
        8.2,
        BODY,
    )
    p.save()


def gates(d, out):
    maps = load(d / "diagnostics/maps.json")
    p = Plot(out / "spatial", "Patch gates and changes in visual features", height=375)
    p.text(
        7,
        36,
        "First four validation questions with usable box annotations. Each row is one question and image.",
        8.5,
        BODY,
    )
    keys = ["foreground", "direct_gate", "loop_gate", "direct_merged_change", "loop_merged_change"]
    changes = np.concatenate([np.ravel(m[k]) for m in maps for k in keys[-2:]])
    vmax = float(np.percentile(changes, 99))
    for j, label in enumerate(["Box coverage", "Direct gate", "Loop gate", "Direct change", "Loop change"]):
        p.text(97 + 89 * j, 54, label, 8.8, INK, "b", "center")
    for i, m in enumerate(maps):
        y = 63 + 66 * i
        p.text(7, y + 18, "Question", 7.8, BODY)
        p.text(7, y + 31, m["question_id"], 8.8, INK, "b", limit=44)
        p.text(7, y + 43, f"{m['width']} × {m['height']}", 7.8, BODY)
        for j, k in enumerate(keys):
            heat(p, 56 + 89 * j, y, 82, 56, np.array(m[k]), 1 if j < 3 else vmax)
        p.line(7, y + 61, 497, y + 61, LIGHT, 0.5)
    for x, cap, right in [
        (7, "Gate or box coverage", "1"),
        (261, "Change at merger", f"≥ {vmax * 100:.1f}%"),
    ]:
        p.text(x, 340, cap, 8.5, INK, "b")
        p.text(x + 99, 340, "0", 8, BODY, align="right")
        colorbar(p, x + 104, 340, 87)
        p.text(x + 196, 340, right, 8, BODY)
    p.text(
        7,
        355,
        "Change is relative to each merged token’s K=1 norm. Both change columns use a common scale.",
        8.2,
        BODY,
    )
    p.text(
        7,
        367,
        "The darkest shade includes all values at or above the pooled 99th percentile across those two columns.",
        8.2,
        BODY,
    )
    p.save()


def effects(d, out):
    """Report each fixed model separately with question-weighted paired effects."""
    sets = (
        ("heldout", "Additional test-dev questions", "8,000 questions on 386 images"),
        ("independent", "Additional validation images", "One question on each of 8,000 images"),
    )
    rows = []
    for sub, title, note in sets:
        group = []
        for seed, path in ((42, d), (43, d / "seed43")):
            results = path / sub / "summary.json"
            if not results.exists():
                if seed == 42:
                    raise FileNotFoundError(results)
                continue
            summary = load(results)
            for ref in ("base", "direct"):
                record = summary["comparisons"]["loop_minus_" + ref]
                group.append((ref.title(), str(seed), BODY if ref == "base" else VIOLET, record))
        entry = d / "entry" / sub / "summary.json"
        if entry.exists():
            group.append(("Entry", "42", STEEL, load(entry)["comparisons"]["loop_minus_entry"]))
        rows.append((title, note, group))
    effect_plot(
        out / "effects",
        rows,
        "Effect of a second pass relative to each control",
        "Each point shows Loop minus the named control. Bars give paired 95% intervals from 5,000 image resamples.",
        "Accuracy differences are in percentage points. Intervals condition on each fitted model. Base is the frozen K=1 model.",
        "Direct corrects the first output. Entry corrects the input using early features. All heads use the same training questions.",
    )


def effect_plot(path, rows, title, legend, note1, note2):
    """Share scales between groups and retain the numeric estimate beside each interval."""
    height = 121 + sum(23 + 19 * len(group) for _, _, group in rows)
    p = Plot(path, title, height)
    p.text(7, 36, legend, 8.3, BODY)
    p.text(7, 59, "Control", 8.8, INK, "b")
    if any(seed for _, _, group in rows for _, seed, _, _ in group):
        p.text(71, 59, "Seed", 8.8, INK, "b", "right")
    panels = [
        ("accuracy_pp", "(a)  Accuracy (pp)", "Higher favors Loop", 91, 231, 4),
        ("nll", "(b)  Answer NLL", "Lower favors Loop", 301, 443, 5),
    ]
    scales = []
    for key, heading, subtitle, x0, x1, _ in panels:
        extent = max(abs(bound) for _, _, g in rows for *_, r in g for bound in r[key]["ci95"])
        unit = 0.1 if key == "accuracy_pp" else 0.001
        scales.append(math.ceil((extent + 0.01 * unit) / (2 * unit)) * 2 * unit)
        p.text(x0, 59, heading, 9.6, INK, "b")
        p.text(x1 + 45, 59, subtitle, 8.2, BODY, align="right")
    offset = 68
    for index, (group_title, note, group) in enumerate(rows):
        n = len(group)
        p.rect(7, offset, 490, 17, FAINT)
        p.text(11, offset + 11.5, group_title, 8.7, INK, "b")
        p.text(493, offset + 11.5, note, 8.2, BODY, align="right")
        start = offset + 17
        for (key, _, _, x0, x1, _), end in zip(panels, scales, strict=True):
            for i in range(5):
                x = x0 + (x1 - x0) * i / 4
                p.line(
                    x,
                    start,
                    x,
                    start + 19 * n,
                    BODY if i == 2 else LIGHT,
                    0.65 if i == 2 else 0.45,
                    (1.6, 1.8) if i == 2 else (),
                )
                if index == len(rows) - 1:
                    digits = 1 if key == "accuracy_pp" else 3
                    value = (i - 2) * end / 2
                    label = f"{value:+.{digits}f}".replace("-", "−") if i != 2 else "0"
                    p.text(x, start + 19 * n + 12, label, 7.65, BODY, align="center")
        for j, (reference, seed, col, metrics) in enumerate(group):
            y = start + j * 19 + 9.5
            p.text(11, y + 3, reference, 8.6, col, "b")
            if seed:
                p.text(68, y + 3, seed, 8.3, BODY, align="right")
            for (key, _, _, x0, x1, prec), end in zip(panels, scales, strict=True):
                values = metrics[key]
                lo, hi, avg = [
                    (x0 + x1) / 2 + v * (x1 - x0) / (2 * end) for v in (*values["ci95"], values["estimate"])
                ]
                p.line(lo, y, hi, y, col, 1)
                for x in (lo, hi):
                    p.line(x, y - 2.1, x, y + 2.1, col, 0.8)
                p.point(avg, y, col, "square" if seed == "43" else "circle", 2.1)
                s = f"{values['estimate']:+.{prec}f}".replace("-", "−")
                p.text(x1 + 48, y + 3, s, 8.4, col, "b", "right")
            p.line(7, y + 9.5, 497, y + 9.5, LIGHT, 0.4)
        offset = start + 19 * n + 6
    p.text(7, height - 19, note1, 8, BODY)
    p.text(7, height - 7, note2, 8, BODY)
    p.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("results/feedback"))
    parser.add_argument("--output", type=Path, default=Path("results/feedback"))
    options = parser.parse_args()
    training(options.data, options.output)
    gates(options.data, options.output)
    if (options.data / "independent/summary.json").exists():
        effects(options.data, options.output)
