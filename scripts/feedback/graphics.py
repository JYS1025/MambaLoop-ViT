"""Shared paper-width drawing primitives for the GQA plots and reports."""

import json
import math
import subprocess
from pathlib import Path

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

FONTS = Path("/usr/share/fonts/truetype/liberation")
for name, weight in [("d", "Regular"), ("b", "Bold")]:
    pdfmetrics.registerFont(TTFont(name, str(FONTS / f"LiberationSans-{weight}.ttf")))

INK, BODY, LIGHT, RULE = "#1B2A38", "#354553", "#DDE4E9", "#B9C5CF"
SAGE, VIOLET, STEEL, FAINT = "#2E7564", "#63558F", "#366C91", "#F2F3F4"
# The legend and plotted paths share the same color, marker and dash.
BASE = BODY, None, (3, 2)
DIRECT = VIOLET, "square", (4, 2)
LOOP = SAGE, "circle", ()
GAP = STEEL, None, ()


def load(path):
    return json.loads(path.read_text())


class Plot:
    """Use PDF points with a top-left origin, matching the 7-inch architecture figures."""

    def __init__(self, path, title, height=354):
        self.path, self.h = path, height
        path.parent.mkdir(exist_ok=True, parents=True)
        self.c = Canvas(str(path.with_suffix(".pdf")), pagesize=(504, height), invariant=True)
        self.c.setTitle(title)
        self.c.setAuthor("MambaLoop-ViT")
        self.rect(0, 0, 504, height, "#FFFFFF")
        self.text(7, 16, title, 11.8, INK, "b", limit=374)
        self.text(497, 16, "Qwen3.5-2B   ·   GQA", 9.2, BODY, align="right")
        self.line(7, 23, 497, 23, RULE, 0.6)

    def text(self, x, y, label, size=8.5, color=INK, font="d", align="left", limit=None):
        w = pdfmetrics.stringWidth(str(label), font, size)
        left = x - (0 if align == "left" else w if align == "right" else 0.5 * w)
        if size < 7.5 or left < 2 or left + w > 502 or not size <= y <= self.h - 2 or (limit and w > limit):
            raise ValueError(("Check label size or placement", label, left, w, limit))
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

    def point(self, x, y, col, marker, r=1.9):
        self.c.setFillColor(HexColor(col))
        if marker == "square":
            self.rect(x - r, y - r, 2 * r, 2 * r, col)
        elif marker == "circle":
            self.c.circle(x, self.h - y, r, fill=1, stroke=0)
        elif marker == "ring":
            self.c.setStrokeColor(HexColor(col))
            self.c.setLineWidth(0.9)
            self.c.setDash()
            self.c.setFillColor(HexColor("#FFFFFF"))
            self.c.circle(x, self.h - y, r, fill=1, stroke=1)
        elif marker == "diamond":
            self.c.saveState()
            self.c.translate(x, self.h - y)
            self.c.rotate(45)
            self.c.rect(-r, -r, 2 * r, 2 * r, fill=1, stroke=0)
            self.c.restoreState()
        elif marker is not None:
            raise ValueError(marker)

    def key(self, x, label, style, y=36):
        color, marker, dash = style
        self.line(x, y - 3, x + 16, y - 3, color, 1.25, dash)
        self.point(x + 8, y - 3, color, marker)
        self.text(x + 20, y, label, 8.6)

    def save(self):
        self.c.showPage()
        self.c.save()
        subprocess.run(
            ["pdftoppm", "-png", "-singlefile", "-r", "300", self.path.with_suffix(".pdf"), self.path],
            check=True,
        )


def axes(p, x, y, h, title, note, y_ticks, decimals, x_ticks, domain):
    """Return the coordinate maps used for both data and tick marks."""

    def u(n):
        return x + 201 * (n - domain[0]) / (domain[1] - domain[0])

    def v(n):
        return y + h * (y_ticks[-1] - n) / (y_ticks[-1] - y_ticks[0])

    p.text(x - 29, y - 21, title, 10, INK, "b", limit=231)
    p.text(x - 29, y - 9, note, 8.2, BODY, limit=231)
    for value in y_ticks:
        t = 0 if abs(value) < 1e-9 else value
        p.text(x - 5, v(t) + 2.6, f"{t:.{decimals}f}".replace("-", "−"), 7.7, BODY, align="right")
        p.line(x, v(t), x + 201, v(t), LIGHT if t else RULE, 0.6)
    for n, label in x_ticks:
        p.text(u(n), y + h + 11, label, 7.8, BODY, align="center")
    return u, v


def chart(p, x, y, title, note, series, *, end=32000, chosen=None, zero=False, h=80):
    values = np.concatenate([b for _, _, b in series])
    lo, hi = values.min(), values.max()
    if zero:
        lo, hi = min(lo, 0), max(hi, 0)
    if hi == lo == 0:
        hi = 0.0001
    padding = 0.05 * max(hi - lo, 0.0001)
    lo = 0 if zero and lo == 0 else lo - padding
    hi = 0 if zero and hi == 0 else hi + padding
    step = 10 ** math.floor(math.log10((hi - lo) / 4))
    step *= next(k for k in [1, 2, 2.5, 5, 10] if step * k >= (hi - lo) / 4)
    ticks = np.arange(math.floor(lo / step), math.ceil(hi / step) + 1) * step
    digits = max(0, math.ceil(-math.log10(step)))
    digits += int(abs(step - round(step, digits)) > 1e-9)
    xs = range(0, end + 1, 25000 if end == 100000 else 8000)
    labels = [(n, f"{n // 1000}k" if n else "0") for n in xs]
    u, v = axes(p, x, y, h, title, note, ticks, digits, labels, (0, end))
    if chosen:
        p.line(u(chosen), y, u(chosen), y + h, BODY, 0.7, (1.5, 2))
    curves(p, u, v, series)


def curves(p, u, v, series, *, width=1.2):
    for (color, marker, dash), a, b in series:
        pts = [(u(i), v(j)) for i, j in zip(a, b, strict=True)]
        line = p.c.beginPath()
        line.moveTo(pts[0][0], p.h - pts[0][1])
        for i, j in pts[1:]:
            line.lineTo(i, p.h - j)
        p.c.setStrokeColor(HexColor(color))
        p.c.setLineWidth(width)
        p.c.setDash(dash)
        p.c.drawPath(line)
        for i, j in pts[:: max(1, len(pts) // 6)]:
            p.point(i, j, color, marker, 1.8)


HEAT = np.array([[242, 243, 244], [189, 221, 211], [106, 177, 159], [46, 117, 100], [27, 42, 56]])


def shade(v):
    i = float(np.clip(v, 0, 1)) * 4
    j = min(int(i), 3)
    rgb = np.rint((j + 1 - i) * HEAT[j] + (i - j) * HEAT[j + 1]).astype(int)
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
        p.line(x, y + i * scale, x + nx * scale, y + i * scale, RULE, 0.4)
    for i in [0, nx]:
        p.line(x + i * scale, y, x + i * scale, y + ny * scale, RULE, 0.4)


def colorbar(p, x, y, length=72):
    for i in range(100):
        p.rect(x + i * length / 100, y - 6.5, length / 100 + 0.05, 6.5, shade(i / 99))
