# Rebuild the feedback figures and report

The lightweight numerical audit is independent of the graphics packages. Run `python -m experiments.feedback.verify --primary-only` from the project root for the two head initializations and the linear probe. The full command omits that flag and also checks the input control and attention intervention when available.

To redraw the figures, use Python with NumPy, ReportLab and FontTools. Install Poppler's `pdftoppm` and DejaVu Sans regular and bold TTFs in the standard Debian location. Supply Nanum Gothic regular and bold files named `NanumGothic-Regular.ttf` and `NanumGothic-Bold.ttf` under `FONT_DIR` for the Korean PDF. Use the released data and the original run assumptions for the narrative.

```bash
python scripts/feedback/plots.py
FONT_DIR=/path/to/nanum/fonts python scripts/feedback/report.py
```

The renderer reads the data files and adds the original study's interpretation. Update the text and assumptions before adapting to a different study. In the standalone training plot, the x-axis counts questions per branch. On the spatial plot the last two columns share a single scale clipped at the pooled 99th percentile of the four displayed examples. The underlying numerical records are unmodified.

`release.py` is a collection script for this study's local run directories, plan snapshots, performance audits, adapter checks and GPU logs. It checks the planned and executed comparisons before collecting the numerical traces. It refuses changes to existing, nonidentical data files. Users of the released data can run the numerical audit and graphics directly without those local directories.

The candidate-gate extension uses `release_mamba.py` after the separate GPU evaluation, readout and export checks. The independent numerical audit is `python -m experiments.bimamba.verify` and expects both sets of released tables. The optional Mamba binary is unnecessary for numerical checks.
