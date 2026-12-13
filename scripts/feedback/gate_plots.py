"""Draw the controlled acceptance experiment and fixed-scale gate maps."""

import argparse
from pathlib import Path

import numpy as np
from plots import BLUE, BODY, FAINT, INK, LIGHT, ORANGE, TEAL, Plot, heat, load, shade
from reportlab.lib.colors import HexColor

ROOT = Path(__file__).resolve().parents[2]
MINT, SKY, SAND = "#E2F4EF", "#E8F0FB", "#FFF1E7"
HEADS = ("mlp_direct", "mlp_loop", "bimamba_direct", "bimamba_loop")
LABELS = ("MLP Direct", "MLP Loop", "Bi-Mamba Direct", "Bi-Mamba Loop")


def arrow(p, start, end, color=BODY):
    x, y = start
    u, v = end
    size = 4.3
    delta = np.asarray([u - x, v - y])
    direction = delta / np.linalg.norm(delta)
    normal = np.asarray([direction[1], -direction[0]])
    vertices = [
        np.asarray(end),
        end - size * direction + size * 0.6 * normal,
        end - size * direction - size * 0.6 * normal,
    ]
    p.line(x, y, u - size * direction[0], v - size * direction[1], color, 1.1)
    path = p.c.beginPath()
    for i, (s, t) in enumerate(vertices):
        (path.moveTo if i == 0 else path.lineTo)(float(s), p.h - float(t))
    path.close()
    p.c.setFillColor(HexColor(color))
    p.c.drawPath(path, fill=1, stroke=0)


def node(p, x, y, w, text, sub, bg=FAINT, fg=INK):
    p.rect(x, y, w, 42, bg)
    p.text(x + w / 2, y + 17, text, 10.3, fg, "b", "center", w - 8)
    p.text(x + w / 2, y + 32, sub, 8.8, BODY, "d", "center", w - 8)


def panel(p, y, letter, title, note):
    p.text(28, y, letter, 11.5, TEAL, "b")
    p.text(47, y, title, 11.5, INK, "b")
    p.text(p.w - 28, y - 0.5, note, 9, BODY, align="right")


def architecture(out):
    p = Plot(out / "architecture", "Question-guided refinement with a candidate gate", width=820, height=494)
    panel(p, 68, "A", "Frozen vision and language path", "Bypass the gate for the original K = 1 prediction")
    spans = [
        (28, 111, "Blocks 0–11", "image to X", FAINT, INK),
        (159, 130, "F   ·   12–19", "first pass  H = F(X)", SKY, BLUE),
        (309, 153, "Y = H + G × Δ", "one scalar per patch", MINT, TEAL),
        (482, 144, "Blocks 20–23", "original merger", FAINT, INK),
        (646, 146, "Language model", "one greedy answer", FAINT, INK),
    ]
    for i, (x, w, label, sub, bg, fg) in enumerate(spans):
        node(p, x, 84, w, label, sub, bg, fg)
        if i:
            arrow(p, (x - 20, 105), (x - 2, 105))
    p.text(
        28,
        144,
        "The second pass reuses the original F, including the trained vision adapters and positional inputs.",
        9.2,
        BODY,
    )
    p.line(28, 157, 792, 157, LIGHT)
    panel(p, 180, "B", "Two ways to propose a change", "Train the same head separately in each condition")
    node(p, 28, 222, 122, "X, H, question", "patches and words")
    node(p, 174, 222, 162, "Proposal P", "D = 0.2 × tanh(WP + b)", MINT, TEAL)
    arrow(p, (150, 243), (172, 243))
    p.line(336, 243, 355, 243)
    p.line(355, 216, 355, 270)
    p.point(355, 243, BODY, 1.8)
    for y, name, expr, detail, bg, fg in (
        (195, "Direct", "C = H + rms(H) × D", "24 block calls", SAND, ORANGE),
        (249, "Loop", "C = F(X + rms(X) × D)", "32 block calls", SKY, BLUE),
    ):
        arrow(p, (355, y + 21), (375, y + 21))
        p.rect(377, y, 248, 42, bg)
        p.text(390, y + 18, name, 10.6, fg, "b")
        p.text(390, y + 32, detail, 8.5, BODY)
        p.text(547, y + 25, expr, 10, INK, "d", "center", 151)
        p.line(625, y + 21, 645, y + 21)
    p.line(645, 216, 645, 270)
    arrow(p, (645, 243), (663, 243))
    node(p, 665, 222, 127, "Δ = C − H", "candidate change")
    p.text(
        28,
        310,
        "Choose one branch. The zero-initialized direction starts both branches at H. RMS is computed separately for each patch.",
        9.2,
        BODY,
    )
    p.line(28, 324, 792, 324, LIGHT)
    panel(
        p,
        347,
        "C",
        "Acceptance after the candidate",
        "Replace both scans by patchwise MLPs for the matched control",
    )
    node(p, 28, 379, 153, "H, Δ and P", "normalize and project")
    arrow(p, (181, 400), (200, 400))
    p.text(268, 373, "Raster order", 9.2, INK, "b", "center")
    for i in range(8):
        x = 202 + 17 * i
        p.rect(x, 391, 15.5, 18, SKY if i < 4 else MINT)
        p.text(x + 7.75, 403.5, str(i), 8.2, BLUE if i < 4 else TEAL, "b", "center")
    p.text(269, 430, "2 × 4 example", 8.2, BODY, align="center")
    arrow(p, (339, 400), (358, 400))
    p.rect(360, 364, 150, 72, MINT)
    p.text(435, 382, "Two Mamba-2 scans", 9.5, TEAL, "b", "center")
    arrow(p, (379, 397), (491, 397), TEAL)
    arrow(p, (491, 410), (379, 410), TEAL)
    p.text(435, 427, "independent weights", 8.5, BODY, align="center")
    arrow(p, (510, 400), (529, 400))
    node(p, 531, 379, 131, "Align and fuse", "restore Qwen order")
    arrow(p, (662, 400), (681, 400))
    node(p, 683, 379, 109, "Gate G", "sigmoid", MINT, TEAL)
    p.line(28, 450, 792, 450, LIGHT)
    p.text(
        28,
        471,
        "Only the proposal and gate networks train. The auxiliary box classifier is used during training. No boxes are needed for prediction.",
        9.1,
        BODY,
    )
    p.save()


def maps(folder, output):
    items = load(folder / "dev/maps.json")
    if len(items) != 4:
        raise ValueError("Require first four development examples")
    p = Plot(
        output / "acceptance", "How much of each candidate enters the visual state?", width=820, height=586
    )
    p.text(
        28,
        66,
        "Patch acceptance on the first four development questions. All maps use the same absolute scale.",
        9.8,
        BODY,
    )
    for c, name in enumerate(LABELS):
        p.text(196 + 167 * c, 93, name, 10.8, INK, "b", "center")
    for i, entry in enumerate(items):
        y = 107 + i * 109
        p.text(28, y + 34, f"Image {i + 1}", 9.4, INK, "b")
        p.text(28, y + 49, entry["image_id"], 8.6, BODY)
        for j, key in enumerate(HEADS):
            values = np.asarray(entry["maps"][key])
            x = 196 + 167 * j
            heat(p, x - 76, y, 152, 76, values, 1.0)
            p.text(
                x, y + 89, f"mean {values.mean():.3f}     SD {values.std():.3f}", 8.3, BODY, align="center"
            )
        if i < 3:
            p.line(28, y + 99, 792, y + 99, LIGHT, 0.5)
    p.text(28, 563, "Keep H", 8.9, BODY)
    for i in range(128):
        p.rect(80 + i * 1.6, 555, 1.64, 8, shade(i / 127))
    p.text(295, 563, "Accept C", 8.9, BODY)
    p.text(
        792,
        563,
        "0 = closed    ·    1 = fully open    ·    SD across patches in each image",
        8.9,
        BODY,
        align="right",
    )
    p.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "results/bimamba")
    parser.add_argument("--output", type=Path, default=ROOT / "results/bimamba")
    parser.add_argument("--architecture-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    architecture(args.output)
    if not args.architecture_only:
        maps(args.data, args.output)
