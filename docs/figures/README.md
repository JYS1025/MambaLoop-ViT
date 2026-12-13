# Looped vision encoder figures

Each figure is a single editable PowerPoint slide. Use the vector PDF at full text width for a paper. The PNG previews are 2100 × 1475 pixels at 300 dpi. The design width is 177.8 mm.

| Figure | Backbone | Shared blocks | Files |
|---|---|---|---|
| 1 · Proposed spatial gate | Qwen2.5-VL-3B | 16–19 | [PDF](bimamba.pdf) · [PPTX](bimamba.pptx) · [PNG](bimamba.png) |
| 2 · Evaluated GRU control | Qwen3.5-2B | 12–19 | [PDF](gru.pdf) · [PPTX](gru.pptx) · [PNG](gru.png) |
| 3 · Question-guided Bi-Mamba | Qwen3.5-2B | 12–19 | [PDF](../../results/bimamba/architecture.pdf) · [PPTX](../../results/bimamba/architecture.pptx) · [PNG](../../results/bimamba/architecture.png) |

## How to read the panels

**(a) Encoder.** Block numbers start at zero and include both endpoints. The early stage includes patch embedding. The first pass runs the shared blocks once. K counts all passes, so K=1 skips panel (b). In Figures 1 and 2, only the language model sees the question. In Figure 3, the proposal also uses the question.

**(b) Refinement.** The same block group proposes a change. The gate reads the current state and the proposed change. Figure 3 also supplies the proposal features to the gate. Each scalar multiplies all channels of one token's change. The identity path carries the current state directly to the sum.

**(c) Gate.** The six numbered positions illustrate correspondence. The dark cell identifies patch 2 throughout. Its color encodes position, without indicating a measured gate value. The example grid abstracts away native window packing and merge constraints.

### Figure 1 · Spatial context within one step

![Two independent Mamba-2 scans process the patches in opposite directions. Patch 2 is aligned across both scans before the scalar readout.](bimamba.png)

The [proposal](../mamba_gated_looped_vision.pdf) restores raster order separately for each image. Each direction has its own parameters and starts with a fresh state at every refinement. The gate aligns the backward features, concatenates both directions, projects them, and computes a sigmoid readout. It returns the scalars to native token order before the update. In the output grid, the indices on *g* identify patches at a fixed step. This original Qwen2.5-VL design has no accuracy result. Figure 3 describes the Qwen3.5 experiment.

### Figure 2 · Memory across steps for one patch

![Two calls to the shared GRU cell at K=3. Patch 2 passes its memory to the second call and each state feeds a separate application of the shared scalar readout.](gru.png)

In the [GRU implementation](../../experiments/gru_gating/gate.py), each row of the GRU input corresponds to one patch. Here *h* and *δ* are the rows of the current state and proposed change for patch 2. At K=3 the indices on *g* identify the two gate calls. Both use the same GRUCell and scalar readout. Only the patch's GRU state travels between the cells. The [100K experiments](../../results/) also train rank-8 LoRA adapters in all 24 vision blocks.

### Figure 3 · Deciding how much of the candidate to accept

![Question embeddings guide a correction to the original input. The second pass proposes a candidate. Its difference from the first output enters a spatial gate, which controls the update.](../../results/bimamba/architecture.png)

The [implemented model](../../experiments/bimamba/model.py) retains $X$ and $H=F_\theta(X)$ from the first pass. The proposal $P$ combines both states with the question embeddings. The matrix $W$ in panel (b) maps $P$ to the direction before tanh. The function $s$ computes RMS over the channels of one patch. The Direct control has its own training run and skips the second pass.

In panel (c), the model projects the scaled state and difference, adds $P$ and normalizes the result before restoring raster order. Each direction has independent weights. Fusion aligns the two sequences by patch, concatenates them, applies a linear projection and then layer normalization. The model returns the logits to native order before sigmoid. See the [full equations](../../experiments/bimamba/README.md).

## Reuse and verification

The [LaTeX specification](../mamba_gated_looped_vision.tex) includes Figure 1 and retains a compact TikZ fallback. For a two-column paper, use a `figure*` environment with `graphicx` and `\includegraphics[width=\textwidth]{figures/bimamba.pdf}`. The matching file for Figure 2 is `figures/gru.pdf`.

The figures follow [paper-figure](https://github.com/JYS1025/paper-figure/tree/8150c7e29c392c77f1cb128655bd8149d3f13880). The native slides use the portable PptxGenJS engine and the sage–lavender palette. The composition keeps the same three views across all three figures. The final slides make the ungated first pass, residual path, scan alignment and GRU readouts explicit. Each cell, label and arrow is editable. Equations use formatted text runs with subscripts.

| Saved file | Shapes | Directed connectors | Groups | Embedded pictures | PDF expressions checked |
|---|---:|---:|---:|---:|---:|
| Bi-Mamba | 71 | 37 | 4 | 0 | 8 |
| GRU | 67 | 28 | 2 | 0 | 8 |
| Question-guided Bi-Mamba | 75 | 44 | 4 | 0 | 9 |

The saved files passed OOXML schema checks, label and directed-edge checks, and connector attachment checks. LibreOffice Impress 24.2.7.2 rendered the PPTX files to PDF. Poppler produced the previews. The PDF embeds Liberation Sans, Liberation Serif and DejaVu Sans. The smallest measured subscript is 7.1 pt at the design width. Review included side-by-side comparisons with the initial compositions and grayscale inspection at publication width. Desktop Microsoft PowerPoint editing remains untested.

### Adding a figure

Reuse the existing [builder](source/build.mjs) for architecture diagrams. Keep the three panels in order, use sage for shared ViT blocks, lavender for the gate and steel blue for state. Keep the image grid and patch 2 aligned across panels. The verifier checks the shared colors, page size, font set, minimum 7 pt type and preview dimensions in addition to each variant’s graph and formulas. Review the exported PDF beside the reference at publication width and check the grayscale preview before publishing. For statistical plots, use the [shared plotting code](../../scripts/feedback/README.md) to draw directly from the measurement files.

For published data figures, export the text and marks as vectors. Keep the 177.8 mm width, Liberation Sans text at 7.5 pt or larger, and a 2,100-pixel PNG. A plot can use more height when it separates overlapping curves. If two conditions share a scale, keep the same limits. Print the denominator and the direction of comparisons. Review grayscale and check overlapping traces at the final width. Run the figure audit below with every new plot staged. It checks the page, preview, text palette and label bounds. Assess curve visibility and scientific meaning separately.

### Rebuild in a separate directory

The reference environment used Linux, Python 3.12, Node.js 22, npm, LibreOffice Impress, Poppler utilities, and the Liberation and DejaVu fonts. Run from the repository root. The commands use an isolated checkout and leave the published files untouched.

```bash
workspace=$(mktemp -d)
tool="$workspace/paper-figure"
git clone --quiet https://github.com/JYS1025/paper-figure.git "$tool"
git -C "$tool" checkout --quiet 8150c7e29c392c77f1cb128655bd8149d3f13880
engine="$tool/ports/claude/paper-figure"
python3 -m venv "$workspace/venv"
export FIGURE_PYTHON="$workspace/venv/bin/python"
"$FIGURE_PYTHON" -m pip install -r "$engine/requirements.txt"
npm install --ignore-scripts --no-save --no-package-lock --prefix "$engine" pptxgenjs@4.0.1
git ls-files -z 'results/*.png' 'reports/*.png' | xargs -0 \
  "$FIGURE_PYTHON" docs/figures/source/verify.py "$tool" --plots
bash docs/figures/source/rebuild.sh "$tool" "$workspace/output"
```

The [builder](source/build.mjs) and [OOXML formatting pass](source/finish.py) recreate the original slides. The [verifier](source/verify.py) checks the intended graph and selected math regions in the saved PDFs. Its font and position checks target the reference Linux renderer. Inspect new renders after changing fonts or layout. To retain hand edits, work on a copy of the latest PPTX and export that copy directly.
