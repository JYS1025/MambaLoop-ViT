# Rebuild the feedback figures and report

The lightweight numerical audit is independent of the graphics packages. Run `python -m experiments.feedback.verify --primary-only` from the project root for the two head initializations and the linear probe. The full command omits that flag and also checks the input control and attention intervention when available.

All data figures use [one renderer](graphics.py). The reference run used Python 3.12, NumPy 2.5.4, ReportLab 4.4.4 and Poppler’s `pdftoppm`. Install the Liberation Sans regular and bold TTFs under `/usr/share/fonts/truetype/liberation/`. Each 177.8 mm vector PDF has a matching 300 dpi PNG preview. The minimum label size is 7.5 pt. Colors follow the [architecture series](../../docs/figures/). Lines and markers distinguish the training paths in grayscale.

For the Korean report, also install FontTools 4.69.1 and DejaVu Sans regular and bold under `/usr/share/fonts/truetype/dejavu/`. Set `FONT_DIR` to the folder containing `NanumGothic-Regular.ttf` and `NanumGothic-Bold.ttf`.

```bash
python scripts/plot_results.py
python scripts/plot_diagnostics.py
python scripts/feedback/plots.py
python scripts/feedback/gate_plots.py
FONT_DIR=/path/to/nanum/fonts python scripts/feedback/report.py
```

The renderer reads the data files and adds the original study's interpretation. Update the text and assumptions before adapting to a different study. In the standalone training plot, the x-axis counts questions per branch. On the spatial plot the last two columns share a single scale clipped at the pooled 99th percentile of the four displayed examples. The underlying numerical records are unmodified.

The [historical renderer](../plot_diagnostics.py) writes the pilot and four diagnostic plots into `docs/build/diagnostics`, mirroring their locations under `reports/`. Review this separate copy before publishing. The pilot draws each method separately on common scales and keeps the original 50-update training mean. The attention-only comparison uses a 500-update mean. Both use every recorded update. The historical renderer reads the published CSVs, three diagnostic summaries and [additional aggregate inputs](../../results/feedback/history/diagnostic_inputs.json). Its optional `--collect` mode checks these inputs against the local experiment archives. The architecture and data figure [audit](../../docs/figures/#rebuild-in-a-separate-directory) works with the released files.

`release.py` is a collection script for this study's local run directories, plan snapshots, performance audits, adapter checks and GPU logs. It checks the planned and executed comparisons before collecting the numerical traces. It refuses changes to existing, nonidentical data files. Users of the released data can run the numerical audit and graphics directly without those local directories.

The [candidate-gate audit](../../experiments/bimamba/README.md#numerical-audit-of-the-reported-comparisons) uses the verifier for the main evaluation and same-image readout. The current versions of `release_mamba.py` and `experiments.bimamba.verify` also expect a separate location intervention that is on hold. The numerical audit requires NumPy and no optional Mamba binaries.
