"""Check architecture figures against the method and screen the plots at publication width."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from itertools import pairwise
from pathlib import Path
from zipfile import ZipFile

import pdfplumber
from lxml import etree
from PIL import Image

WIDTH_MM = 177.8


def check_plot(preview):
    """Require vector text, the shared type scale, legible labels and a 300 dpi preview."""
    pdf = preview.with_suffix(".pdf")
    with pdfplumber.open(pdf) as document:
        page, = document.pages
        chars = sorted((c for c in page.chars if c["text"].strip()), key=lambda c: c["top"])
        fonts = {c["fontname"].split("+")[-1] for c in chars}
        if page.width != 504 or page.images or fonts != {"LiberationSans", "LiberationSans-Bold"}:
            raise SystemExit(f"Unexpected layout, fonts or embedded images in {pdf}")
        if min(c["size"] for c in chars) < 7.5 or max(c["size"] for c in chars) > 12:
            raise SystemExit(f"Unexpected type scale in {pdf}")
        palette = {"1b2a38", "354553", "2e7564", "63558f", "366c91"}
        colors = {bytes(round(255*v) for v in c["non_stroking_color"]).hex() for c in chars}
        if not {"1b2a38", "354553"} <= colors <= palette:
            raise SystemExit(f"Unexpected label colors in {pdf}")
        # Permit minor differences in glyph side bearings and baselines.
        for i, c in enumerate(chars):
            if c["x0"] < 0 or c["x1"] > page.width or c["top"] < 0 or c["bottom"] > page.height:
                raise SystemExit(f"Clipped text in {pdf}")
            for other in chars[i + 1:]:
                if other["top"] >= c["bottom"] - 1.2:
                    break
                if min(other["x1"], c["x1"]) - max(other["x0"], c["x0"]) > 0.65:
                    raise SystemExit(f"Overlapping labels at ({c['x0']:.1f}, {c['top']:.1f}) in {pdf}")
        with Image.open(preview) as png:
            if png.width != 2100 or abs(png.height - page.height * 300 / 72) > 1:
                raise SystemExit(f"Unexpected preview dimensions for {preview}")
            png.verify()
    print(preview, "publication size, vector text, label bounds and preview checked")


def check_style(deck, pdf):
    """Keep new diagrams on the same page, type scale and semantic colors."""
    with ZipFile(deck) as archive:
        slide = etree.fromstring(archive.read("ppt/slides/slide1.xml"))
    styles = {"first": "E3EFEB", "repeat": "E6E3F2", "gate": "E6E3F2",
              "state": "E2ECF3", "image.patch2": "366C91", "llm": "F2F3F4"}
    for node in slide.findall(".//{*}sp"):
        name = node.find("./{*}nvSpPr/{*}cNvPr").get("name")
        if name in styles:
            fill = node.find("./{*}spPr/{*}solidFill/{*}srgbClr")
            if fill is None or fill.get("val") != styles[name]:
                raise SystemExit(f"{deck.name} changed the color of {name}")
    with Image.open(pdf.with_suffix(".png")) as png:
        if png.size != (2100, 1475):
            raise SystemExit(f"Unexpected preview dimensions for {deck.name}")
        png.verify()
    with pdfplumber.open(pdf) as document:
        page, = document.pages
        if abs(page.width - 504) > 0.02 or abs(page.height - 354) > 0.02:
            raise SystemExit(f"Unexpected paper size for {pdf.name}")
        fonts = {c["fontname"].split("+")[-1] for c in page.chars}
        if fonts != {"LiberationSans", "LiberationSans-Bold", "LiberationSerif",
                     "LiberationSerif-Italic", "DejaVuSans"} or min(c["size"] for c in page.chars) < 7:
            raise SystemExit(f"Unexpected fonts or small type in {pdf.name}")


def chain(*names):
    return list(pairwise(names))


def contract(name):
    """Specify the intended graph independently of the PowerPoint authoring code."""
    nodes = {
        "question": "Question q", "llm": "Frozen\nLLM", "answer": "ŷ", "merge": "Merger",
        "multiply": "•", "add": "+", "heading.a": "(a)  Looped vision encoder",
    }
    guided = name == "architecture"
    groups = ["image.grid"]
    edges = chain("image", "pre", "first", "repeat", "post", "merge", "llm", "answer")
    edges += chain("question", "llm") + chain("state", "carry", "add")
    edges += chain("difference", "multiply", "add", "next") + chain("difference", "gate", "multiply")
    if guided:
        nodes.update({
            "backbone": "Qwen3.5-2B   ·   Question-guided Bi-Mamba",
            "pre": "Early\nViT\n0–11", "first": "First pass\nFθ  ·  12–19\nUngated",
            "post": "Late\nViT\n20–23", "repeat": "Refinement (b)\nK = 2",
            "transition.0": "X", "transition.1": "H", "transition.K": "Y", "retained": "X",
            "heading.b": "(b)  Candidate and update",
            "iteration": "Direct control   C = H + s(H)D    ·    s is patch RMS",
            "state": "X, H, q", "proposal": "Proposal P\nD = 0.2 tanh(WP)",
            "candidate": "Loop candidate\nC = Fθ(X + s(X)D)\nShared 12–19",
            "context": "H, P", "carry": "Identity  H", "difference": "Δ = C − H",
            "gate.symbol": "G", "update": "Y = H + G ⊙ Δ", "next": "Y", "broadcast": "One scalar per patch",
        })
        edges += chain("question", "repeat") + chain("pre", "retained", "repeat")
        edges += chain("state", "proposal", "candidate", "difference")
        edges += chain("state", "context", "gate") + chain("proposal", "context")
    else:
        nodes.update({
            "heading.b": "(b)  One refinement step",
            "repeat": "Refinement (b)\nK − 1 times", "iteration": "t = 1, …, K − 1",
            "transition.0": "H0", "transition.1": "H1", "transition.K": "HK",
            "proposal": "Shared ViT proposal\nΔt = Fθ(Ht) − Ht", "state": "Ht", "next": "Ht+1",
            "difference": "Δt", "carry": "Identity", "gate.symbol": "Gt",
            "update": "Ht+1 = Ht + Gt ⊙ Δt", "broadcast": "One scalar per token",
        })
        edges += chain("state", "proposal", "difference") + chain("state", "gate")
    for i in range(1, 7):
        nodes[f"image.patch{i}"] = str(i)

    if guided:
        nodes.update({
            "scope": "Width 128   ·   Independent scans per image", "concat": "H, Δ, P",
            "project": "Project\n+ P\nLN", "fuse": "Align\nFuse", "readout": "Linear",
            "sigmoid": "σ", "gates.symbol": "G",
        })
        edges += chain("concat", "project", "raster") + chain("native", "sigmoid", "gates")
    if name == "bimamba":
        nodes.update({
            "backbone": "Qwen2.5-VL-3B   ·   Bi-Mamba proposal",
            "pre": "Early\nViT\n0–15", "first": "First pass\nFθ  ·  16–19\nUngated",
            "post": "Late\nViT\n20–31",
            "scope": "Independent scans per image and step", "concat": "[Ht, Δt]",
            "project": "Linear\nLN\ndg = 128",
            "fuse": "Align\nConcat\nLinear", "readout": "Linear\nSigmoid",
            "gates.symbol": "Gt",
        })
        edges += chain("concat", "raster", "project") + chain("native", "gates")
    if name != "gru":
        nodes.update({
            "heading.c": "(c)  Bidirectional Mamba-2 gate", "gate": "Bi-Mamba gate  (c)",
            "raster": "Raster\norder", "native": "Native\norder", "gates.shape": "N × 1",
        })
        groups += ["gates.grid", "forward.strip", "backward.strip"]
        edges += chain("fuse", "readout", "native")
        for direction, indices in [("forward", range(1, 7)), ("backward", range(6, 0, -1))]:
            nodes[direction + ".label"] = "Mamba-2 " + direction
            tokens = {f"{direction}.token{i}": str(i) for i in indices}
            nodes.update(tokens)
            edges += chain("raster" if guided else "project", direction, "fuse") + chain(*tokens)
        for i in range(1, 7):
            nodes[f"gates.patch{i}"] = f"g{i}"
    else:
        nodes.update({
            "backbone": "Qwen3.5-2B   ·   GRU control", "heading.c": "(c)  Per-token GRU across depth",
            "pre": "Early\nViT\n0–11", "first": "First pass\nFθ  ·  12–19\nUngated",
            "post": "Late\nViT\n20–23", "gate": "GRU gate  (c)",
            "scope": "K = 3    ·    Two gate calls", "initial": "s0 = 0",
            "definition.z": "zt = LN(Win[ht, δt])", "definition.width": "128 per patch",
            "definition.reset": "Reset per image", "patch.name": "Patch 2",
        })
        groups.append("patch.grid")
        edges += chain("initial", "cell1") + chain("memory1", "cell2")
        for i in range(1, 7):
            nodes[f"patch.patch{i}"] = str(i)
        for i in ("1", "2"):
            nodes.update({"input" + i: "z" + i, "cell" + i: "GRUCell\nShared", "memory" + i: "s" + i,
                          "head" + i: "Linear → σ", "scalar" + i: "g" + i})
            edges += chain("input" + i, "cell" + i, "memory" + i, "head" + i, "scalar" + i)
    return {"publicationWidthMm": WIDTH_MM, "slides": [
        {"nodes": nodes, "edges": edges, "groups": groups, "nativeOnly": True, "exactEdges": True}
    ]}


def typography(pdf):
    # One expression per region, coordinates in PDF points from the upper left.
    regions = [
        ("initial state", "H0", [98, 35, 115, 53]),
        ("candidate change", "Δt = Fθ(Ht) − Ht", [104, 145, 185, 162]),
        ("next state", "Ht+1", [448, 136, 475, 158]),
        ("residual update", "Ht+1 = Ht + Gt ⊙ Δt", [364, 173, 466, 192]),
    ]
    if pdf.stem == "architecture":
        regions = [
            ("pass count", "K = 2", [225, 54, 255, 68]),
            ("direct control", "C = H + s(H)D", [338, 92, 416, 107]),
            ("direction", "D = 0.2 tanh(WP)", [69, 149, 155, 163]),
            ("second pass", "C = Fθ(X + s(X)D)", [173, 141, 266, 157]),
            ("candidate change", "Δ = C − H", [285, 140, 340, 156]),
            ("residual update", "Y = H + G ⊙ Δ", [404, 174, 486, 191]),
            ("gate inputs", "H, Δ, P", [8, 287, 47, 303]),
            ("patch 2", "g2", [474, 277, 486, 294]),
            ("gate shape", "N × 1", [465, 314, 494, 330]),
        ]
    elif pdf.stem == "bimamba":
        regions += [
            ("gate input", "[Ht, Δt]", [8, 285, 46, 304]),
            ("projection width", "dg = 128", [108, 297, 148, 315]),
            ("patch 2", "g2", [474, 277, 486, 294]),
            ("gate shape", "N × 1", [465, 314, 494, 330]),
        ]
    else:
        regions += [
            ("projection", "zt = LN(Win[ht, δt])", [400, 265, 495, 283]),
            ("zero state", "s0 = 0", [87, 279, 118, 298]),
            ("first memory", "s1", [219, 279, 234, 298]),
            ("second output", "g2", [364, 320, 379, 340]),
        ]
    return {
        "pdfSha256": hashlib.sha256(pdf.read_bytes()).hexdigest(), "publicationWidthMm": WIDTH_MM,
        "regions": [
            {"name": key, "page": 1, "expectedText": text, "boundsPt": bounds,
             "expectedFonts": ["LiberationSerif", "LiberationSerif-Italic"] + (["DejaVuSans"] if "⊙" in text else []),
             "minSizePt": 7, "minRelativeSize": 0.55}
            for key, text, bounds in regions
        ],
    }


def verify(name, figures, scripts):
    def audit(tool, *args):
        result = subprocess.run([sys.executable, scripts / tool, *args], stdout=subprocess.PIPE, text=True, check=False)
        data = json.loads(result.stdout)
        if result.returncode or data.get("warnings"):
            raise SystemExit(f"{name} {tool} failed: {data.get('errors')} {data.get('warnings')}")
        return data

    deck, pdf = figures / (name + ".pptx"), figures / (name + ".pdf")
    check_style(deck, pdf)
    with tempfile.TemporaryDirectory() as tmp:
        graph = Path(tmp) / "graph.json"
        graph.write_text(json.dumps(contract(name)))
        plan = Path(tmp) / "regions.json"
        plan.write_text(json.dumps(typography(pdf)))
        doc = audit("pptx.py", "inspect", deck, "--contract", graph, "--pub-width-mm", str(WIDTH_MM))
        schema = audit("pptx.py", "validate", deck)
        flow = audit("flow_audit.py", deck)["summary"]
        math = audit("typography_audit.py", pdf, "--plan", plan)
    if not schema["complete"] or flow["geometryUnchecked"] or flow["requiringRenderedReview"]:
        raise SystemExit(f"{name} needs structural review. Schema complete={schema['complete']}, flow={flow}")
    for region in math["regions"]:
        if region["reviewReasons"]:
            raise SystemExit(f"{name} {region['name']}: {region['reviewReasons']}")
    print(name, doc["slides"][0]["counts"], len(schema["checkedParts"]), "parts checked,",
          len(math["regions"]), "expressions checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper_figure", type=Path, help="Path to the paper-figure checkout")
    parser.add_argument("figures", type=Path, nargs="?")
    parser.add_argument("--plots", type=Path, nargs="+", default=[], help="Also check published plot PNG/PDF pairs")
    args = parser.parse_args()
    docs = Path(__file__).resolve().parents[1]
    variants = ("bimamba", "gru", "architecture")
    for variant in variants:
        published = docs.parents[1] / "results/bimamba" if variant == "architecture" else docs
        verify(variant, args.figures or published, args.paper_figure / "ports/claude/paper-figure/scripts")
    for png in args.plots:
        if png.stem not in variants:
            check_plot(png)
