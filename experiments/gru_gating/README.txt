GRU-gated looped Qwen3.5 vision encoder
=====================================

Both 100K runs finished on 2026-11-16. GQA development exact match reached
69.5% for K=2 and 69.6% for K=3 on the same 1,000 questions. See results/
for the exported tables, paired differences and K=2 gate diagnostics.
The reference CLI below can start a new run. Queue status files, acceleration
plans, and checkpoints refer to the original local run and stay outside Git.

Architecture
------------
This is the GRU counterpart of the existing TokenLSTMGate control. It generates
token-scalar visual update gates; it does not replace the Transformer group.

  H_0 = E_pre(image)
  H_1 = F_shared(H_0)                        # original first pass, no gate
  S_0 = 0                                   # per-image, per-token, width 128
  for t = 1, ..., K-1:
      candidate = F_shared(H_t)
      delta = candidate - H_t
      Z_t = LayerNorm(W_in [H_t ; delta])
      S_t = GRUCell(Z_t, S_(t-1))
      G_t = sigmoid(W_out S_t + b_g)         # [number of tokens, 1]
      H_(t+1) = H_t + G_t * delta
  V = E_post(H_K)
  answer = FrozenLLM(OriginalMerger(V), question)

The GRU's internal equations follow torch.nn.GRUCell:

  r = sigmoid(W_ir Z + b_ir + W_hr S_prev + b_hr)
  u = sigmoid(W_iu Z + b_iu + W_hu S_prev + b_hu)
  n = tanh(W_in Z + b_in + r * (W_hn S_prev + b_hn))
  S = (1 - u) * n + u * S_prev

The GRU's u retains the gate-memory state. The separate outer G accepts a VISUAL
update. Their conventions are different. Reset acts on the GRU memory branch,
not on the input to F_shared. These internal GRU matrices are distinct from the
input/output projections in the architecture above.

K=1 bypasses all gate computation and follows the native encoder path. As with
the other experiments, PiSSA reparameterization itself can introduce tiny FP32
rounding differences from the unmodified pretrained weights.

K=2 calls the gate ONCE with zero previous state. It tests a GRU-parameterized
gate, but cannot test memory across refinement steps. With the chosen zero
recurrent biases, recurrent weight and reset-branch gradients are zero at K=2;
this is expected, not a detached graph. K=3 calls the same gate twice and tests
actual depth recurrence. Compare K=3 against the supplied naive K=3 control too.

There is no spatial communication inside this GRU gate: tokens are independent
batch rows. The inherited Qwen adapter restores raster order for each image,
applies the gate, and restores Qwen's native order. State is local to each
encoder forward and each image; it is never cached, shared across images, or
detached between loops. Still images only; the inherited video rejection applies.

Configuration and parameter counts
----------------------------------
Backbone: pinned Qwen/Qwen3.5-2B from upstream.lock.json.
Loop: blocks 12 through 19 inclusive (start=12, stop=20), K=2 or K=3.
Gate: projected width 128, scalar sigmoid output, output bias -2.0 (initial
acceptance about 0.119), internal GRU retention/update bias +1.0, all other GRU
biases zero. Output weight initialization std=0.001, input Xavier uniform.
The gate is initialized with seed+202, preserving the training RNG state.

Instantiated counts for vision hidden size 1024 and gate width 128:
  Input projection:       262,144
  LayerNorm:                  256
  GRUCell:                 99,072
  Output projection:          129
  Total GRU gate:         361,601
  Existing LSTM gate:     394,625
  Difference:             33,024 fewer parameters for GRU

The existing cached all-vision attention+MLP PiSSA LoRA tensors contain
3,145,728 parameters. LoRA + GRU therefore trains 3,507,329 parameters.
These are architecture counts, not measurements of GPU memory or throughput.

The shipped configs preserve the existing 100K experiment's datasets, one-epoch
horizon, seed, image resolution 384, gradient accumulation 8, all-vision LoRA
r=8/alpha=16, full-SVD PiSSA cache, LR schedule, and evaluation milestones.
Gate LR=1e-4; LoRA LR=3e-5. Vision/LoRA/gate stay FP32, decoder weights stay frozen
NF4 with BF16 computation, TF32 remains disabled. Original merger is frozen.
Frozen downstream modules remain in the autograd graph. No quantization is
applied to the vision encoder or gate.

The reference configs specify microbatch 1 and sequential examples. The separate
GRU execution layer overlaps two independent microbatch-one graphs and caches
identical dequantized frozen NF4 weights. Effective batch stays 8. Reference
config and initial tensors stay unchanged; actual execution is recorded in each
new checkpoint's execution_policy and k2/k3 execution_history.jsonl.
Training/evaluation use the existing nonblocking GPU lock, so they refuse to
start while another experiment owns it. The authorized 100K queue starts K3
after successful K2 completion; it stops on failed jobs or changed inputs.

Commands (run from repository root)
----------------------------------
CPU correctness and related regression tests:

  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src:. .venv/bin/python -m pytest -q tests/test_gru_gating.py tests/test_baselines.py tests/test_window_spectral.py tests/test_training_pipeline.py tests/test_hybrid_precision.py

CLI help (does not load the model or use the GPU):

  PYTHONPATH=src:. .venv/bin/python -m experiments.gru_gating.cli --help

After the GPU is free, begin with one update for a memory/gradient smoke test:

  PYTHONPATH=src:. .venv/bin/python -m experiments.gru_gating.cli train --config experiments/gru_gating/configs/gru_k2_100k.json --output artifacts/gru_gating/k2_seed42 --stop-after-updates 1

Resume to a 10K review point WITHOUT changing the 100K learning-rate horizon:

  PYTHONPATH=src:. .venv/bin/python -m experiments.gru_gating.cli train --config experiments/gru_gating/configs/gru_k2_100k.json --output artifacts/gru_gating/k2_seed42 --resume artifacts/gru_gating/k2_seed42/checkpoints/latest.pt --stop-after-updates 1250

Continue to 100K only when desired (remove stop-after-updates):

  PYTHONPATH=src:. .venv/bin/python -m experiments.gru_gating.cli train --config experiments/gru_gating/configs/gru_k2_100k.json --output artifacts/gru_gating/k2_seed42 --resume artifacts/gru_gating/k2_seed42/checkpoints/latest.pt

K=3: use configs/gru_k3_100k.json and a fresh, distinct output directory.
Matched naive K=3: use the EXISTING runner and a fresh output directory:

  PYTHONPATH=src:. .venv/bin/python -m experiments.window_spectral.cli train --config experiments/gru_gating/configs/naive_k3_100k.json --output artifacts/gru_gating/naive_k3_seed42 --stop-after-updates 1

Development-set evaluation of a GRU checkpoint:

  PYTHONPATH=src:. .venv/bin/python -m experiments.gru_gating.cli evaluate --checkpoint artifacts/gru_gating/k2_seed42/checkpoints/latest.pt --manifest artifacts/gqa_100k/dev.jsonl --role dev --output artifacts/gru_gating/k2_seed42/dev_manual.json

Artifacts and reproducibility
----------------------------
The new checkpoint family is gru_gated_vision_v1. Existing naive/LSTM checkpoints
cannot be loaded as GRU checkpoints. Reuse the trainer's atomic checkpoints,
optimizer/scheduler/RNG/data-cursor restoration, task-loss/gradient checks,
parameter hashes, split audits, training.jsonl, evaluation metrics, predictions,
and memory/runtime logs. Gate and LoRA receive separate optimizer LR groups.
New source hashes, initial gate hash, initial LoRA hash, and gate counts are
recorded in experiment.json and validated on resume/evaluation.

Keep artifacts/window_spectral/pissa_full_vision_r8_a16_fp32.pt alongside trained
adapters. Loading trained A/B tensors alone into an unmodified pretrained W is
incorrect: the same cached initial factors must reconstruct the PiSSA residual
first. The reused runtime does this before restoring trained LoRA/gate tensors.
Do not edit source/configs or move their referenced artifacts mid-experiment;
strict identity checking rejects a changed experiment on resume/evaluation.

Validation and limits
---------------------
65 CPU tests passed across the five test files above, including 26 new cases:
independent GRU equation reference, gate shape/range and FP32 autocast boundary,
K=1 bitwise equivalence on the actual tiny HF Qwen vision model, shared block
and gate objects, gate=0/native and gate=1/naive limits, frozen-tail gradients,
optimizer updates, K=2 vs K=3 recurrent gradients, no state detachment, rectangular
and differently sized image isolation, checkpointed gradients, PiSSA + GRU
runtime composition and LoRA whitelist, and bitwise parameter equality between
uninterrupted and checkpoint-resumed tiny training. Base frozen source/config
hashes (39 files) remained unchanged; the then-active job continued.

The full 2B NF4-decoder GPU preflight passed on two real training questions per
condition. Peak reserved VRAM was 5.12GiB for K2 and 5.43GiB for K3 on those two
questions, not a full-training memory bound. Both gates received task gradients
and changed after an optimizer step. K2 recurrent-weight gradients were zero as
expected; K3 recurrent-weight gradients were nonzero. Initial LoRA tensor hashes
match the completed naive reference exactly. Preflight optimizer changes were
discarded; production training starts with the original initialization.
No GQA accuracy improvement over naive/LSTM is claimed. Such a claim requires
matched loop counts, training data/budget, and evaluation. The
gate also adds parameters, so a parameter-matched MLP remains a useful later
control when testing the benefit of GRU memory itself.

Authorized queue and monitoring (2026-11-15)
------------------------------------------
  Supervisor: scripts/run_gru_100k.py
  Preflight: scripts/preflight_gru_training.py
  Root: artifacts/gru_gating/runs/100k_seed42/
  Status: control/status.json
  Frozen protocol/sources: control/protocol.json, control/source_snapshot.tar.gz
  GPU check: control/gpu_preflight.json
  Per-condition training: k2/training.jsonl and k3/training.jsonl
  Dev evaluation: k2/dev_step_*.json and k3/dev_step_*.json
  Launch metadata: reports/gru_gating/100k_seed42.launch.json

Each condition first runs three actual optimizer updates, then resumes its
checkpoint with the unchanged 100K schedule to verify the CLI resume path.
Evaluation is at 5K/10K/30K/50K/100K; the queue continues past 10K without waiting
for review. Initial, best, milestone and rolling recovery checkpoints are kept.
The queue records heartbeat, loss, progress, memory availability and failure.
Each training stage is bounded to 40 hours, the entire queue to 84 hours. No
final/test inference is scheduled. Production uses the separately validated
execution backend described below.

Validated acceleration (2026-11-15)
-----------------------------------
Six policies were tested for K2 and K3, six optimizer updates per policy,
including longest-input/target and largest-image training cases. Checkpoint
step 125 (1,000 QA) was preserved; all validation updates were discarded.
K3 measurements were repeated in a fresh process to exclude a prior model's
retained references from the memory measurements. Selected backend:
  policy: parallel_two_cached
  workers: 2 independent CUDA streams, ordered gradient accumulation
  frozen NF4 dequantized-weight cache: enabled
  microbatch: 1; gradient accumulation: 8
  precision: original FP32 vision/LoRA/gate, NF4/BF16 decoder, TF32 off

Matched-input benchmark medians (exclude first two warmup updates):
  K2: reference 7.374 s/update -> selected 6.258 s/update (15.1% shorter)
  K3: reference 8.048 s/update -> selected 6.490 s/update (19.4% shorter)
  Peak reserved VRAM: 12.95GiB (K2), 13.97GiB (K3), below the 14GiB
  deployment ceiling, leaving 2GiB within the configured 16GiB allocator cap.

Selected-policy checks: bitwise equal per-example loss, preclip gradients,
gradient norm, updated parameters, AdamW state, scheduler and RNG state; identical
16-question dev predictions and answer NLL. These are finite validation samples,
not a claim of equality over every possible input or of improved task accuracy.
No training hyperparameters, data order, resolution or mathematical loss changed.

Authoritative artifacts:
  reports/gru_gating/execution_optimization/deployment_plan.json
  reports/gru_gating/execution_optimization/deployment_validation.json
  reports/gru_gating/execution_optimization/comparison.json
  reports/gru_gating/execution_optimization/isolated_recheck.json

Historical resume command for the original machine and validated plan only

  PYTHONPATH=src:. .venv/bin/python scripts/run_gru_execution.py --execution-plan reports/gru_gating/execution_optimization/deployment_plan.json --output artifacts/gru_gating/runs/100k_seed42

Run this only if the existing queue is no longer running; queue/GPU locks reject
duplicate jobs. The original single-condition CLI remains the reference runner
and will use sequential, uncached execution unless wrapped explicitly.

Reference: https://docs.pytorch.org/docs/stable/generated/torch.nn.GRUCell.html
