# GQA experiment data

For the continuation experiments and assessments on additional questions and images, see the [feedback results](feedback/README.md) and [candidate-gate results](bimamba/README.md). The counts, files and checksums on this page describe the original series.

The CSVs contain 81,250 optimizer updates across 11 completed runs. Four frozen references bring the total to 15 configurations. All runs use Qwen3.5-2B and seed 42. The evaluation files cover 48 checkpoint/split combinations. Incomplete pilots, debug steps and replays before checkpoint recovery are excluded.

[All evaluation milestones](evaluations.csv) · [Run measurements](runs.csv) · [Paired differences](paired.csv) · [Question types](by_type.csv) · [Training logs](training/)

## Interpreting the series

| ID prefix | Budget per trained condition | LoRA targets | Repeated blocks | Evaluation |
|---|---:|---|---|---|
| `pilot_` | 10K | Attention in 12–15 | 12–15 | Dev and test-dev subsets |
| `attention_` | 100K | Attention in 12–15 | 12–15 | Dev and test-dev subsets |
| `pissa_` | 100K | Attention and MLP in all blocks | 12–19 | Dev subset only |

Block numbers are zero-based and inclusive. K counts the first pass. The 10K pilot and 100K series share 9,954 training question IDs. The 10K milestones in the 100K series follow a 100K learning-rate schedule. Keep them separate from the completed pilot.

### Pilot and earlier attention-only comparison

| Condition | K | Dev | Test-dev |
|---|---:|---:|---:|
| F0 · frozen original | 1 | 61.0% | 54.50% |
| F1 · frozen naive | 3 | 38.4% | 33.10% |
| F2 · frozen fixed | 3 | 61.0% | 54.05% |
| F3 · frozen initial LSTM | 3 | 61.2% | 53.45% |
| P0 · SFT 10K | 1 | 63.8% | 55.50% |
| P1 · naive 10K | 3 | 63.8% | 55.15% |
| P2 · fixed 10K | 3 | 63.1% | 55.05% |
| P3 · learned scalar 10K | 3 | 63.7% | 55.15% |
| P4 · LSTM 10K | 3 | 63.9% | 55.15% |
| Attention-only SFT 100K | 1 | 70.1% | 60.85% |
| Attention-only naive 100K | 3 | 67.1% | 58.80% |

Test-dev here means the same selected 2,000 questions over 386 images. Reuse makes this a descriptive result. These are subset scores. All dev scores use the same 1,000 questions over 930 images.

[![P0–P4 training and development losses shown on common scales](../reports/training_loss_analysis/20261107T090208Z/loss_curves.png)](../reports/training_loss_analysis/20261107T090208Z/loss_curves.pdf)

The plot uses the **first 256 development questions** for periodic NLL measurements. The table uses the full development subset for exact match. The other historical figures examine [naive repetition](../reports/looping_gap/diagnostic_figure.pdf), [LoRA](../reports/lora_diagnosis/diagnostic_figure.pdf), [layer similarity](../reports/window_diagnosis/layer_cka.pdf) and [window placement](../reports/window_diagnosis/window_sweep.pdf). [Rebuild all five figures](../scripts/feedback/README.md) with the published numerical inputs.

### PiSSA comparison

| Condition | 5K | 10K | 30K | 50K | 100K |
|---|---:|---:|---:|---:|---:|
| SFT K=1 | 64.9% | 66.0% | 66.9% | 68.4% | 69.3% |
| Naive K=2 | 63.4% | 65.8% | 67.7% | 68.8% | 68.3% |
| GRU K=2 | 63.9% | 66.1% | 66.1% | 67.6% | 69.5% |
| GRU K=3 | 66.2% | 64.9% | 65.5% | 66.8% | 69.6% |

The release contains no matched naive PiSSA K=3 result. Comparing the two GRU rows changes both computation and the number of gate calls. It cannot isolate the effect of the GRU's memory.

## File guide

- [runs.csv](runs.csv) records parameter counts, memory peaks from each terminal session, the sum of logged update durations, initialization hashes and SHA-256 of the local source log. Update durations exclude evaluation, queue and restart overhead. Peak reserved memory reflects both the model and execution policy.
- [training/](training/) contains one row per optimizer update with mean answer NLL, gradient norm before clipping, duration in seconds, and optimizer learning rates in group order. Each update processes eight questions.
- [splits/](splits/) stores question and image identifiers, train order by experiment family, and source checksums. Read IDs as strings to preserve leading zeros. GQA images, questions and reference answers can be obtained from the [original source](https://cs.stanford.edu/people/dorarad/gqa/download.html).
- [evaluations.csv](evaluations.csv) contains full-subset answer NLL and exact match as fractions. [dev_loss_256.csv](dev_loss_256.csv) holds 85 smaller checks on the first 256 dev questions. [by_type.csv](by_type.csv) groups the full evaluations by structural, semantic and detailed labels.
- [correct_dev.csv](correct_dev.csv) and [correct_testdev.csv](correct_testdev.csv) encode exact match per question as 1 or 0. The suffix of each column is the number of training examples seen. Frozen references have suffix `_0`.
- [paired.csv](paired.csv) gives A minus B in percentage points. Each of 2,000 paired bootstrap replicates samples images with replacement and computes the question-weighted gap. The 95% percentile intervals use seed 42. Prediction agreement compares actual answer strings, so two wrong answers may disagree.
- [gate_k2/](gate_k2/) records inference interventions on the terminal GRU K=2 checkpoint. Empty cells in [interventions.csv](gate_k2/interventions.csv) mark questions outside the 128-question subset. Agreement columns compare each intervention to the normal run. The bypass reuses GRU-trained LoRA weights. The independently trained SFT control has its own weights.

[![K=2 initial and learned gate distributions, and relative update norms by image](gate_k2/distribution.png)](gate_k2/distribution.pdf)

[Token gates](gate_k2/token_gates.npz) are stored as numeric arrays in raster order within each image. Both parameter sets receive the same trained hidden features. Load the data without deserializing model objects.

```python
import numpy as np

with np.load("results/gate_k2/token_gates.npz", allow_pickle=False) as data:
    i = 0
    start, stop = data["offsets"][i:i+2]
    print(data["image_ids"][i], data["learned"][start:stop].mean())
    print(data["initial_on_trained_features"][start:stop].mean())
```

## Recheck and regenerate

Run from the repository root. The first two commands need only Python and the system checksum utility. The [development curves](development.pdf) and [gate histograms](gate_k2/distribution.pdf) use the same [plotting environment](../scripts/feedback/README.md) as the later studies. The numerical records retain their original checksums.

```bash
python3 scripts/verify_results.py
sha256sum -c results/SHA256SUMS
python3 scripts/plot_results.py
```

The [exporter](../scripts/export_results.py) requires the completed local run directories, original GQA manifests, full prediction files and the [K=2 diagnostic](../scripts/diagnose_gru_gate.py) outputs. It checks sample order, evaluation coverage and scores against the local references before exporting. To rebuild with the original artifacts, use a new output directory.

```bash
PYTHONPATH=src:. .venv/bin/python scripts/export_results.py --output artifacts/rebuilt_results
```

The public correctness indicators support recounting scores. Rechecking strings against the original labels or reloading a trained checkpoint requires the corresponding local artifacts.
