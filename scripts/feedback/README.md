# Rebuild the feedback figures and report

The lightweight numerical audit is independent of the graphics packages. Run `python -m experiments.feedback.verify --primary-only` from the project root for the two head initializations and the linear probe. The full command omits that flag and also checks the input control and attention intervention when available.

All data figures use [one renderer](graphics.py). The reference run used Python 3.12, NumPy 2.5.4, ReportLab 4.4.4 and Poppler’s `pdftoppm`. Install the Liberation Sans regular and bold TTFs under `/usr/share/fonts/truetype/liberation/`. Each 177.8 mm vector PDF has a matching 300 dpi PNG preview. The minimum label size is 7.5 pt. Colors follow the [architecture series](../../docs/figures/). Lines and markers distinguish the training paths in grayscale.

For the Korean report, also install FontTools 4.69.1 and DejaVu Sans regular and bold under `/usr/share/fonts/truetype/dejavu/`. Set `FONT_DIR` to the folder containing `NanumGothic-Regular.ttf` and `NanumGothic-Bold.ttf`.

```bash
python scripts/plot_results.py
python scripts/feedback/plots.py
python scripts/feedback/gate_plots.py
FONT_DIR=/path/to/nanum/fonts python scripts/feedback/report.py
```

The renderer reads the data files and adds the original study's interpretation. Update the text and assumptions before adapting to a different study. In the standalone training plot, the x-axis counts questions per branch. On the spatial plot the last two columns share a single scale clipped at the pooled 99th percentile of the four displayed examples. The underlying numerical records are unmodified.

`release.py` is a collection script for this study's local run directories, plan snapshots, performance audits, adapter checks and GPU logs. It checks the planned and executed comparisons before collecting the numerical traces. It refuses changes to existing, nonidentical data files. Users of the released data can run the numerical audit and graphics directly without those local directories.

The candidate-gate extension uses `release_mamba.py` after the separate GPU evaluation, readout and export checks. The independent numerical audit is `python -m experiments.bimamba.verify` and expects both sets of released tables. The optional Mamba binary is unnecessary for numerical checks.
