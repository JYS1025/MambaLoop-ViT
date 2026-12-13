"""Render compact stand-alone charts directly from the feedback tables."""

import argparse
import itertools
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

FONT = Path("/usr/share/fonts/truetype/dejavu")
for name, suffix in [("d", ""), ("b", "-Bold")]:
    pdfmetrics.registerFont(TTFont(name, str(FONT / f"DejaVuSans{suffix}.ttf")))
INK, BODY, LIGHT, WHITE, FAINT = "#152D3E", "#516978", "#DCE4E7", "#FFFFFF", "#F0F5F5"
TEAL, ORANGE, BLUE, GREY = "#00756B", "#C85824", "#245CA1", "#6B7880"
COL = {"base": GREY, "direct": ORANGE, "loop": TEAL, "gap": BLUE}


def load(path):
    return json.loads(path.read_text())


class Plot:
    def __init__(self, path, title, width=810, height=475):
        self.path, self.w, self.h = path, width, height
        self.c = Canvas(
            str(path.with_suffix(".pdf")), pagesize=(width, height), invariant=True, pageCompression=1
        )
        self.c.setTitle(title)
        self.c.setAuthor("MambaLoop-ViT")
        self.rect(0, 0, width, height, WHITE)
        self.text(28, 33, title, 16, INK, "b")
        self.text(width - 28, 32, "Qwen3.5-2B   /   GQA", 9, BODY, "d", "right")
        self.line(28, 45, width - 28, 45, LIGHT, 1.0)

    def text(self, x, y, label, size=9, color=INK, font="d", align="left", limit=None):
        w = pdfmetrics.stringWidth(str(label), font, size)
        left = x - (0 if align == "left" else w if align == "right" else 0.5 * w)
        if left < 2 or left + w > self.w - 2 or (limit is not None and w > limit):
            raise ValueError(("out of bounds", label, left, w, limit))
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font, size)
        self.c.drawString(left, self.h - y, str(label))

    def rect(self, x, y, w, h, col):
        self.c.setFillColor(HexColor(col))
        self.c.rect(x, self.h - y - h, w, h, fill=True, stroke=False)

    def line(self, x, y, u, v, col=BODY, width=1, dash=()):
        self.c.setStrokeColor(HexColor(col))
        self.c.setLineWidth(width)
        self.c.setDash(dash)
        self.c.line(x, self.h - y, u, self.h - v)

    def point(self, x, y, col, r=2.5, square=False):
        if square:
            self.rect(x - r, y - r, 2 * r, 2 * r, col)
        else:
            self.c.setFillColor(HexColor(col))
            self.c.circle(x, self.h - y, r, fill=1, stroke=0)

    def save(self):
        self.c.showPage()
        self.c.save()
        subprocess.run(
            [
                "pdftoppm",
                "-png",
                "-singlefile",
                "-r",
                "144",
                str(self.path.with_suffix(".pdf")),
                str(self.path),
            ],
            check=True,
        )


def chart(p, x, y, label, note, series, chosen=None, zero=False):
    w, h = 308, 104
    values = np.concatenate([np.array(b) for _, _, b in series])
    lo, hi = values.min(), values.max()
    if zero:
        lo, hi = min(lo, 0), max(hi, 0)
    span = max(hi - lo, 0.0001)
    padding = 0.09 * span
    lo -= padding
    hi += padding
    if zero and np.min(values) >= 0:
        lo = 0
    if zero and np.max(values) <= 0:
        hi = 0
    step = 10 ** math.floor(math.log10((hi - lo) / 4))
    step *= next(k for k in [1, 2, 2.5, 5, 10] if step * k >= (hi - lo) / 4)
    lo = math.floor(lo / step) * step
    hi = math.ceil(hi / step) * step
    digits = max(1, math.ceil(-math.log10(step)))
    if abs(step - round(step, digits)) > 1e-9:
        digits += 1
    v = lambda n: y + h - h * (n - lo) / (hi - lo)
    u = lambda k: x + w * k / 32000
    p.text(x - 41, y - 24, label, 10.8, INK, "b")
    p.text(x - 41, y - 10, note, 8.2, BODY)
    for t in np.linspace(lo, hi, round((hi - lo) / step) + 1):
        if abs(t) < 1e-7:
            t = 0
        p.text(x - 7, v(t) + 2.5, f"{t:.{digits}f}", 7.8, BODY, "d", "right")
        p.line(x, v(t), x + w, v(t), LIGHT if t else "#9EB0B8", 0.65)
    for n in [0, 8000, 16000, 24000, 32000]:
        p.text(u(n), y + h + 14, f"{n // 1000}k" if n else "0", 8, BODY, "d", "center")
    if chosen:
        p.line(u(chosen), y, u(chosen), y + h, "#506675", 0.9, (2, 2))
    for key, a, b in series:
        pts = list(zip([u(z) for z in a], [v(z) for z in b]))
        col = COL[key]
        for (i, j), (k, l) in itertools.pairwise(pts):
            p.line(i, j, k, l, col, 1.6, (4, 2) if key == "base" else ())
        if len(a) <= 8 and key != "base":
            for i, j in pts:
                p.point(i, j, col, 2.5, square=key == "direct")


def training(d, out):
    p = Plot(out / "training", "Does a second pass improve the answer loss?")
    dev = load(d / "dev/summary.json")
    xs = sorted(map(int, dev["losses"]))
    rows = [json.loads(v) for v in (d / "run/updates.jsonl").read_text().splitlines()]
    assert len(rows) == 4000
    for x, key, title in [
        (28, "base", "Frozen K=1"),
        (147, "direct", "Direct correction"),
        (285, "loop", "Feedback loop"),
    ]:
        p.line(x, 63, x + 16, 63, COL[key], 1.8, (3, 2) if key == "base" else ())
        if key != "base":
            p.point(x + 8, 63, COL[key], 2.4, key == "direct")
        p.text(x + 21, 66, title, 9, INK, "d")
    p.text(p.w - 28, 66, f"Common checkpoint at {dev['selected'] // 1000}k questions", 9, BODY, "d", "right")
    data = [(k, xs, [dev["losses"][str(j)][k] for j in xs]) for k in ("base", "direct", "loop")]
    chart(
        p,
        69,
        112,
        "A   Validation answer NLL",
        "Mean across 1,000 questions. Lower is better.",
        data,
        dev["selected"],
    )
    gap = [
        np.mean([r["loop"]["nll"] - r["direct"]["nll"] for r in rows[i : i + 200]])
        for i in range(0, len(rows), 200)
    ]
    chart(
        p,
        464,
        112,
        "B   Training NLL difference",
        "Loop minus Direct in 1,600-question bins. Negative favors Loop.",
        [("gap", range(800, 32000, 1600), gap)],
        zero=True,
    )
    for x, metric, title, unit, factor in [
        (69, "gate_std", "C   Within-image gate variation", "Mean standard deviation of patch gates.", 1),
        (
            464,
            "delta_rms",
            "D   Relative correction size (%)",
            "RMS before the repeated blocks or before the one-pass tail.",
            100,
        ),
    ]:
        series = [
            (
                k,
                range(200, 32000, 400),
                [factor * np.mean([r[k][metric] for r in rows[i : i + 50]]) for i in range(0, len(rows), 50)],
            )
            for k in ("direct", "loop")
        ]
        chart(p, x, 298, title, unit, series, zero=True)
    p.line(28, 436, 782, 436, LIGHT, 0.8)
    p.text(
        28,
        455,
        "Horizontal axes count additional training questions per method. Panels C and D use 400-question bins. Training order and data match.",
        8.8,
        BODY,
    )
    p.save()


def shade(v):
    palette = np.array([[243, 247, 248], [182, 223, 217], [74, 174, 160], [0, 110, 107], [19, 46, 63]])
    i = float(np.clip(v, 0, 1)) * 4
    j = min(int(i), 3)
    rgb = np.rint((j + 1 - i) * palette[j] + (i - j) * palette[j + 1]).astype(int)
    return "#{:02x}{:02x}{:02x}".format(*tuple(rgb))


def heat(p, x, y, width, height, a, ceiling):
    ny, nx = a.shape
    scale = min(width / nx, height / ny)
    x += 0.5 * (width - scale * nx)
    y += 0.5 * (height - scale * ny)
    for i in range(ny):
        for j in range(nx):
            p.rect(x + j * scale, y + i * scale, scale + 0.07, scale + 0.07, shade(a[i, j] / ceiling))
    for i in [0, ny]:
        p.line(x, y + i * scale, x + nx * scale, y + i * scale, "#ACBEC4", 0.4)
    for i in [0, nx]:
        p.line(x + i * scale, y, x + i * scale, y + ny * scale, "#ACBEC4", 0.4)


def gates(d, out):
    maps = load(d / "diagnostics/maps.json")
    p = Plot(out / "spatial", "Where did the visual tokens change?", height=566)
    p.text(
        28,
        64,
        "First four validation questions with usable annotations, in manifest order. Each row shows one image and one question.",
        9.3,
        BODY,
    )
    keys = ["foreground", "direct_gate", "loop_gate", "direct_merged_change", "loop_merged_change"]
    changes = np.concatenate([np.ravel(m[k]) for m in maps for k in keys[-2:]])
    vmax = float(np.percentile(changes, 99))
    for j, label in enumerate(["Box coverage", "Direct gate", "Loop gate", "Direct change", "Loop change"]):
        p.text(162 + 136 * j, 91, label, 9.4, INK, "b", "center")
    for i, m in enumerate(maps):
        y = 104 + 97 * i
        p.text(28, y + 35, "Question", 8, BODY)
        p.text(28, y + 51, m["question_id"], 9, INK, "b", limit=63)
        p.text(28, y + 66, f"{m['width']} × {m['height']}", 8, BODY)
        for j, k in enumerate(keys):
            a = np.array(m[k])
            heat(p, 100 + 136 * j, y, 124, 86, a, 1 if j < 3 else vmax)
        p.line(28, y + 91, 782, y + 91, LIGHT, 0.5)
    for x, cap, right in [
        (28, "Gate or patch coverage", "1"),
        (416, "Relative change at merger", f"≥{vmax * 100:.1f}%"),
    ]:
        p.text(x, 516, cap, 9, INK, "b")
        p.text(x + 158, 516, "0", 8.5, BODY, "d", "right")
        for i in range(110):
            p.rect(x + 166 + i, 508, 1.09, 9, shade(i / 109))
        p.text(x + 284, 516, right, 8.5, BODY)
    p.text(
        28,
        545,
        "Merger change is relative to each K=1 token norm. Both change maps use the same scale, clipped at the pooled 99th percentile.",
        8.6,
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
                group.append((ref.title(), str(seed), record))
        entry = d / "entry" / sub / "summary.json"
        if entry.exists():
            group.append(("Entry", "42", load(entry)["comparisons"]["loop_minus_entry"]))
        rows.append((title, note, group))
    n = len(rows[0][2])
    assert n == len(rows[1][2])
    height = 251 + 2 * n * 25
    p = Plot(out / "effects", "What changes when the visual window runs twice?", height=height)
    p.text(
        28,
        65,
        "Each result subtracts the specified control from Loop. Bars show paired 95% intervals from 5,000 image resamples.",
        9.5,
        BODY,
    )
    p.text(28, 95, "Control", 10, INK, "b")
    p.text(132, 95, "Seed", 10, INK, "b", "right")
    panels = [
        ("accuracy_pp", "Accuracy (percentage points)", "higher favors Loop", 173, 402, 4),
        ("nll", "Answer NLL", "lower favors Loop", 484, 705, 5),
    ]
    scales = []
    for key, heading, subtitle, x0, x1, prec in panels:
        extent = max(abs(bound) for _, _, g in rows for _, _, r in g for bound in r[key]["ci95"])
        unit = 0.1 if key == "accuracy_pp" else 0.001
        end = math.ceil((extent + 0.01 * unit) / (2 * unit)) * 2 * unit
        scales.append(end)
        p.text(x0, 95, heading, 10, INK, "b")
        p.text(x1 + 59, 95, subtitle, 8.8, BODY, "d", "right")
    offset = 109
    for group_title, note, group in rows:
        p.rect(27, offset, 756, 23, FAINT)
        p.text(35, offset + 15, group_title, 9.4, INK, "b")
        p.text(776, offset + 15, note, 8.7, BODY, "d", "right")
        start = offset + 23
        for (key, _, _, x0, x1, _), end in zip(panels, scales, strict=True):
            for i in range(5):
                x = x0 + (x1 - x0) * i / 4
                p.line(
                    x,
                    start,
                    x,
                    start + 25 * n,
                    BODY if i == 2 else LIGHT,
                    0.8 if i == 2 else 0.55,
                    (2, 2) if i == 2 else (),
                )
                if offset > 109:
                    digits = 1 if key == "accuracy_pp" else 3
                    value = (i - 2) * end / 2
                    label = f"{value:+.{digits}f}".replace("-", "−") if i != 2 else "0"
                    p.text(x, start + 25 * n + 15, label, 8.3, BODY, "d", "center")
        for j, (reference, seed, metrics) in enumerate(group):
            y = start + j * 25 + 13
            col = {"Base": TEAL, "Direct": ORANGE, "Entry": BLUE}[reference]
            p.text(34, y + 3, reference, 9.3, col, "b")
            p.text(128, y + 3, seed, 9.2, BODY, "d", "right")
            for (key, _, _, x0, x1, prec), end in zip(panels, scales, strict=True):
                values = metrics[key]
                lo, hi, avg = [
                    (x0 + x1) / 2 + v * (x1 - x0) / (2 * end) for v in (*values["ci95"], values["estimate"])
                ]
                p.line(lo, y, hi, y, col, 1.3)
                for x in (lo, hi):
                    p.line(x, y - 3, x, y + 3, col, 1.0)
                p.point(avg, y, col, 3.0, seed == "43")
                s = f"{values['estimate']:+.{prec}f}".replace("-", "−")
                p.text(x1 + 61, y + 3, s, 9.5, col, "b", "right")
            p.line(27, y + 12, 782, y + 12, LIGHT, 0.35)
        offset = start + 25 * n + 7
    p.text(
        28,
        height - 32,
        "Both correction heads share the same SFT checkpoint, training order and questions. Intervals are conditional on the fitted models.",
        8.8,
        BODY,
    )
    p.text(
        28,
        height - 16,
        "Base is frozen. Direct applies a one-pass exit correction."
        + (" Entry applies an input correction using earlier features." if n == 5 else ""),
        8.8,
        BODY,
    )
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
