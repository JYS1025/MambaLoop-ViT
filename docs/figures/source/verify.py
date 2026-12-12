"""Check the two native figures against the method and selected PDF expressions."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

WIDTH_MM = 177.8


def chain(*names):
    return list(zip(names, names[1:]))


def contract(name):
    """Specify the intended graph independently of the PowerPoint authoring code."""
    nodes = {
        "question": "Question q", "llm": "Frozen\nLLM", "answer": "ŷ", "merge": "Merger",
        "repeat": "Refinement (b)\nK − 1 times", "iteration": "t = 1, …, K − 1",
        "transition.0": "H0", "transition.1": "H1", "transition.K": "HK",
        "proposal": "Shared ViT proposal\nΔt = Fθ(Ht) − Ht", "state": "Ht", "next": "Ht+1",
        "difference": "Δt", "carry": "Identity", "multiply": "•", "add": "+",
        "gate.symbol": "Gt", "update": "Ht+1 = Ht + Gt ⊙ Δt", "broadcast": "One scalar per token",
    }
    groups = ["image.grid"]
    edges = chain("image", "pre", "first", "repeat", "post", "merge", "llm", "answer")
    edges += chain("question", "llm")
    edges += chain("state", "proposal", "difference", "multiply", "add", "next")
    edges += chain("state", "carry", "add")
    edges += chain("state", "gate", "multiply") + chain("difference", "gate")
    for i in range(1, 7):
        nodes[f"image.patch{i}"] = str(i)

    if name == "bimamba":
        nodes.update({
            "backbone": "Qwen2.5-VL-3B   ·   Bi-Mamba proposal",
            "pre": "Early\nViT\n0–15", "first": "First pass\nFθ  ·  16–19\nUngated",
            "post": "Late\nViT\n20–31", "gate": "Bi-Mamba gate  (c)",
            "scope": "Independent scans per image and step", "concat": "[Ht, Δt]",
            "raster": "Raster\norder", "project": "Linear\nLN\ndg = 128",
            "fuse": "Align\nConcat\nLinear", "readout": "Linear\nSigmoid",
            "native": "Native\norder", "gates.shape": "N × 1", "gates.symbol": "Gt",
        })
        groups += ["gates.grid", "forward.strip", "backward.strip"]
        edges += chain("concat", "raster", "project") + chain("fuse", "readout", "native", "gates")
        for direction, indices in [("forward", range(1, 7)), ("backward", range(6, 0, -1))]:
            nodes[direction + ".label"] = "Mamba-2 " + direction
            tokens = {f"{direction}.token{i}": str(i) for i in indices}
            nodes.update(tokens)
            edges += chain("project", direction, "fuse") + chain(*tokens)
        for i in range(1, 7):
            nodes[f"gates.patch{i}"] = f"g{i}"
    else:
        nodes.update({
            "backbone": "Qwen3.5-2B   ·   GRU control",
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
    if pdf.stem == "bimamba":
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
        result = subprocess.run([sys.executable, scripts / tool, *args], stdout=subprocess.PIPE, text=True)
        data = json.loads(result.stdout)
        if result.returncode or data.get("warnings"):
            raise SystemExit(f"{name} {tool} failed: {data.get('errors')} {data.get('warnings')}")
        return data

    deck, pdf = figures / (name + ".pptx"), figures / (name + ".pdf")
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
    parser.add_argument("figures", type=Path, nargs="?", default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    for variant in ("bimamba", "gru"):
        verify(variant, args.figures, args.paper_figure / "ports/claude/paper-figure/scripts")
