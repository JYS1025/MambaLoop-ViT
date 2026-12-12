Window / spectral initialization experiments

This extension leaves src/looped_vision and completed experiment configs unchanged.
Recommended starting point: blocks12–19 inclusive, K2; compare16–19/K3 and10–22/K2.
These are hypotheses, not demonstrated optima. See reports/window_spectral/analysis_ko.txt.

Initialization

Uses official PEFT full-SVD PiSSA (not randomized pissa_niter):
  W_res = W - (alpha/r) B0 A0
  W_effective = W_res + (alpha/r) B A
At initialization B=B0,A=A0, so the original transform is preserved up to FP32 rounding.
This is PiSSA, NOT a reproduction of RRT's loop-specific delta-weight SVD.
It changes trainable directions; it does not remove the damage from naive recurrence.

All supplied configs adapt attention+MLP in all24 vision blocks, rank8/alpha16,
3,145,728 trainable parameters, dropout0. Loop location and adapter scope are independent.
Vision/adapter computation stays FP32, TF32 off; frozen decoder stays NF4/BF16.
Original merger and all non-adapter weights remain frozen.

PiSSA checkpoints require the matching initialization artifact. The runtime saves
initial A0/B0 and reconstructs W_res on each fresh model before loading trained A/B.
Keep artifacts/window_spectral/pissa_full_vision_r8_a16_fp32.pt with your checkpoints.
Loading trained A/B directly onto the original W is incorrect. Disabling the adapter
returns W_res, not the original model. Use the separate K1 control for comparisons.
Residual hashes are checked; incompatible or corrupted artifacts fail explicitly.

Commands, from repository root

  PYTHONPATH=src:. .venv/bin/python -m pytest tests/test_window_spectral.py -q

Real-model bounded preflight (existing local artifacts are protected)
  PYTHONPATH=src:. .venv/bin/python -m experiments.window_spectral.preflight

Start a fresh10K pilot only when intended:
  PYTHONPATH=src:. .venv/bin/python -m experiments.window_spectral.cli train \
    --config experiments/window_spectral/configs/primary_12_19_k2_pissa.json \
    --output artifacts/window_spectral/runs/primary_12_19_k2_pissa_seed42

Use a separate output directory for each config. The common initialization artifact
is shared across windows; all configurations use the same label-independent10K subset
of the existing100K training split. Dev remains disjoint from the entire parent train.
Each run records data fingerprints, source hashes, initialization identity, optimizer,
RNG, cursor, memory and metrics using the existing trainer. A shared GPU lock is required
and acquired automatically. The completed 100K comparison is in results/evaluations.csv.

Resume (same config, output, source, model and initialization artifact):
  PYTHONPATH=src:. .venv/bin/python -m experiments.window_spectral.cli train \
    --config experiments/window_spectral/configs/primary_12_19_k2_pissa.json \
    --output artifacts/window_spectral/runs/primary_12_19_k2_pissa_seed42 \
    --resume artifacts/window_spectral/runs/primary_12_19_k2_pissa_seed42/checkpoints/latest.pt

Evaluate:
  PYTHONPATH=src:. .venv/bin/python -m experiments.window_spectral.cli evaluate \
    --checkpoint <run>/checkpoints/best.pt \
    --manifest artifacts/gqa_100k/dev.jsonl --role dev --output <run>/evaluation.json

Matched comparisons

Window effect: k1_pissa, current_12_15_k3_pissa, primary_12_19_k2_pissa,
               late_16_19_k3_pissa, broad_10_22_k2_pissa.
Initialization interaction: k1_zero vs k1_pissa, and
                           primary_12_19_k2_zero vs primary_12_19_k2_pissa.
Compare the change from each matched K1 control, not only raw K2/K3 accuracy.
The broad window executes37 vision blocks; other recurrent candidates execute32.
Measure wall time and memory; do not equate block counts to measured throughput.
Zero-initialized controls use the same full-vision targets and training parameter count.

The pipeline_smoke directory contains a few-update engineering check, not a pilot.
Use a fresh runs/ directory for scientific comparisons. No accuracy improvement has
been established. Confirm promising results at100K, with additional seeds and a fresh
confirmation holdout because the existing final subset has already been inspected.
