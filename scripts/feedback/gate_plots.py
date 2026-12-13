"""Draw fixed-scale gate maps. Architecture figures live in docs/figures/source."""

import argparse
from pathlib import Path

import numpy as np
from plots import BODY, INK, LIGHT, Plot, heat, load, shade

ROOT = Path(__file__).resolve().parents[2]
HEADS = ("mlp_direct", "mlp_loop", "bimamba_direct", "bimamba_loop")
LABELS = ("MLP Direct", "MLP Loop", "Bi-Mamba Direct", "Bi-Mamba Loop")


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
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    maps(args.data, args.output)
