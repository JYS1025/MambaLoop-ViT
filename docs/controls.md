# Earlier Qwen3.5 experiments with attention-only LoRA

The pilot and the attention-only 100K runs have finished. See [the main results](../README.md) for the subsequent PiSSA and GRU experiments. All commands below assume the repository root as the working directory.

This repository implements shared-block vision recurrence and five training
controls for the initial GQA pilot.
The backbone is `Qwen/Qwen3.5-2B`. Spatial Bi-Mamba gating is the subsequent
research method; this implementation first establishes the comparison controls.

## Architecture and precision

The 24-layer, width-1024 vision tower uses blocks **12–15 inclusive** as the shared
group. The first execution is unchanged. Additional executions reuse the same
Transformer and LoRA objects:

```text
H0 = E_pre(image)                         # blocks 0–11
H1 = F_shared(H0)                        # blocks 12–15, first pass
for t = 1 ... K-1:
    candidate = F_shared(Ht)
    delta = candidate - Ht
    H(t+1) = Ht + Gt * delta
visual_tokens = original_merger(E_post(HK))  # blocks 16–23
answer = frozen_language_model(visual_tokens, question)
```

| Case | Method | K | Update gate | Trainable parameters |
|---|---|---:|---|---:|
| P0 | Original + Vision LoRA | 1 | None | 196,608 |
| P1 | Naive loop + Vision LoRA | 3 | 1 | 196,608 |
| P2 | Fixed damping + Vision LoRA | 3 | sigmoid(−2) | 196,608 |
| P3 | Learned scalar + Vision LoRA | 3 | Shared sigmoid(b) | 196,609 |
| P4 | LSTM gate + Vision LoRA | 3 | One scalar per token | 591,233 |

All five use rank-8/alpha-16 LoRA on exactly `attn.qkv` and `attn.proj` in the
shared group. Initial LoRA weights, sample order, training budget, and precision
are matched. Frozen references F0/F1/F2/F3 are evaluation-only original, naive,
fixed-damping, and initial LSTM conditions, respectively.

The decoder's 186 linear layers are frozen NF4 with double quantization and
BF16 compute. Its tied embedding/head remain BF16. Vision, merger, LoRA, and
gates remain **unquantized FP32**, with vision autocast and TF32 disabled.
The frozen merger/decoder retain their computation graph so answer loss reaches
the vision adapters. This is decoder quantization with FP32 Vision LoRA.

The LSTM gate projects `[H; delta]` to width 128, applies LayerNorm and an LSTMCell,
then produces `sigmoid(W_out s + b)` with output bias −2. Tokens are independent
LSTM batch entries; memory recurs across depth, resets for each image/forward,
and does not supply spatial context. K=3 exercises two gate calls. Raster/native
ordering, positional embeddings, image boundaries, and the merger are preserved.
K=1 bypasses gates and matches the corresponding unmodified precision reference.

## Setup

Tested with Python 3.12, PyTorch 2.6.0+cu124, and a GRID A100D-20C (20GB).
The official Transformers clone in `third_party/transformers` is unchanged,
pinned to v5.22.1 / `446a570e62b04a89ea001604ada7366baac2ea67`.
`upstream.lock.json` also pins the model revision.

```bash
bash scripts/bootstrap.sh
.venv/bin/python -m pip install -e '.[hybrid]'
.venv/bin/python scripts/fetch_checkpoint.py
.venv/bin/python -m pytest -q
```

The model is local under `artifacts/checkpoints/Qwen3.5-2B` (about 4.55GB).
Runtime loaders use local files only. Exact environment versions are recorded in
`requirements.lock.txt`; each training checkpoint records source/data/model hashes.
The current environment uses upstream PyTorch DeltaNet/conv fallbacks because
optional optimized kernels are absent. Record kernel changes in timing comparisons.

## Prepare GQA and train

Download the three official balanced annotation files and only the images
needed for the fixed pilot selection:

```bash
.venv/bin/python scripts/fetch_gqa.py --mirror
.venv/bin/python scripts/preflight_gqa.py --run-debug
```

The optional mirror is pinned to a specific revision. Its complete ZIP member
filename/size/CRC index must match the official Stanford archive before any
member is accepted. Each extracted file is checked by CRC and recorded with
SHA256. Omit `--mirror` to transfer directly from Stanford. Files are stored in
`artifacts/datasets/gqa/`, with the selected manifests in `artifacts/gqa_pilot/`.
Preparation can resume without redownloading verified extracted files.

Preflight fully decodes every selected image, checks train/dev token budgets,
and tests all five methods on a separate 128-QA training / 32-QA development
subset. It profiles 20 updates per method and extends P4 to 100 updates. These
debug adapters are kept separate from main training. It performs no final model
evaluation. Logs and measurements are under `artifacts/gqa_preflight/`.
Successful preflight writes `readiness.json`. The pilot launcher checks its
configuration, evidence, source, and data hashes before each condition and
records console output under the pilot's `logs/` directory.

The original pilot used 10,000 train / 1,000 dev /
2,000 final QAs across 10,279 disjoint images (about 2.3GiB including annotations).
All 11,000 train/dev inputs passed the actual processor. All five 20-update
debug jobs and the P4 100-update extension passed, with peak PyTorch reserved
VRAM of 3.06–3.11GiB. Debug dev accuracy did not establish an improvement.
See [the GQA preparation report](../reports/gqa_preparation/REPORT.txt) for evidence
and revised compute estimates (about 15h training plus evaluation/overhead).

For a local rerun, the supervisor writes status to `artifacts/runs/gqa_pilot_seed42/control/status.json`:

```bash
.venv/bin/python scripts/run_gqa_overnight.py --status
```

The supervisor trains all five conditions, checks equal exposure/initialization,
then runs frozen references, final evaluations under the protocol fixed at
launch, gate diagnostics, and paired comparisons. It stops on failures without
changing experiment settings. Duplicate jobs are blocked; resource/status checks
run every 30 seconds, with 36h overall and 8h stage limits.
See [docs/OVERNIGHT.txt](OVERNIGHT.txt) for logs, stopping and strict resume.

Alternatively, use existing local data:

Provide official balanced annotation JSON dictionaries and the corresponding
GQA images under the dataset's terms. Preparation reads local files:

```bash
.venv/bin/python -m looped_vision.train_vqa prepare-gqa \
  --train-questions /data/gqa/train_balanced_questions.json \
  --dev-questions /data/gqa/val_balanced_questions.json \
  --test-questions /data/gqa/testdev_balanced_questions.json \
  --images /data/gqa/images --output artifacts/gqa_pilot

.venv/bin/python -m looped_vision.train_vqa train \
  --config configs/gqa_pilot.json --case P4 \
  --output artifacts/runs/gqa_pilot_seed42/P4
```

Defaults select 10,000 train / 1,000 development / 2,000 final questions. Selection
reserves all test-dev source image IDs before choosing development/training data.
The trainer verifies question IDs, image IDs, and actual image SHA256 across its
train/dev inputs. It never accepts a final manifest as a training argument.
`--plan-only` writes selected paths and `required_images.txt` before images are
available; training still checks actual image files.

The pilot uses one epoch, microbatch 1, accumulation 8, 384×384 maximum pixel
area with aspect ratio retained, AdamW, 3% warmup/cosine, and answer-only CE.
Images are encoded on demand in CPU workers; prompt/full inputs share image
tensors. Oversized inputs fail explicitly rather than silently truncating labels.

```bash
# Run all five conditions sequentially, in separate processes.
bash scripts/run_gqa_pilot.sh configs/gqa_pilot.json artifacts/runs/gqa_pilot_seed42 42

# Continue the same run from its latest optimizer-boundary checkpoint.
.venv/bin/python -m looped_vision.train_vqa train \
  --config configs/gqa_pilot.json --case P4 \
  --output artifacts/runs/gqa_pilot_seed42/P4 \
  --resume artifacts/runs/gqa_pilot_seed42/P4/checkpoints/latest.pt
```

Checkpoints contain only trainable adapters/gates plus optimizer, scheduler,
RNG, sample cursor, and provenance. `latest.pt` supports continuation;
`best.pt` selects the highest development accuracy at an epoch boundary.
Resume checks configuration, initial adapters, environment, source, and data.
`--stop-after-updates N` saves a graceful stop without shortening the LR schedule.

## Evaluation and diagnostics

Lock settings using development results before running final evaluation:

```bash
.venv/bin/python -m looped_vision.train_vqa evaluate \
  --checkpoint artifacts/runs/gqa_pilot_seed42/P4/checkpoints/best.pt \
  --manifest artifacts/gqa_pilot/final.jsonl --role final \
  --output artifacts/runs/gqa_pilot_seed42/P4/final.json

.venv/bin/python -m looped_vision.train_vqa analyze \
  --checkpoint artifacts/runs/gqa_pilot_seed42/P4/checkpoints/best.pt \
  --manifest artifacts/gqa_pilot/dev.jsonl --limit 8 \
  --output artifacts/runs/gqa_pilot_seed42/P4/gates
```

Accuracy uses the official GQA exact string criterion and QA averaging, with
strict prediction coverage. Type summaries, answer NLL, predictions,
generation-cap flags, runtime, and peak VRAM are recorded. `compare` computes
paired image-cluster bootstrap intervals with QA weighting. Those intervals
describe evaluation-image uncertainty conditional on the checkpoints, separately
from training-seed variance. This is not the entire GQA metric suite.
`analyze` exports raster-order gate arrays, absolute 0–1 grayscale PNG maps, and
hidden/update norms and cosine similarities on development images.

Detailed schemas, commands, resume rules, and output layout are in
[docs/TRAINING.txt](TRAINING.txt).

## Validation and implementation map

```bash
# Uses the actual 2B model; writes fresh synthetic fixtures and all CLI logs.
.venv/bin/python scripts/check_main_training.py --output artifacts/main_training_verification
```

This checks all five conditions, adapter updates, common initialization, exact
continuous/resumed training agreement, spawn workers, held-out generation,
paired comparison, and gate-map export. It is a synthetic integration check;
it does not establish GQA quality or a method advantage.

- `model_runtime.py`, `hybrid_precision.py`: model/LoRA setup, precision and provenance.
- `qwen35.py`, `gates.py`, `layout.py`: shared recurrence, gates, and token geometry.
- `gqa_data.py`, `data.py`: split preparation, lazy loading, and answer masking.
- `trainer.py`, `train_vqa.py`: optimizer, checkpoints, resume, and training CLI.
- `training.py`, `evaluation.py`: sparse answer CE and GQA scoring/bootstrap.
- `tests/`: geometry, equivalence, gradients, precision, data, and resume checks.

Earlier feasibility results and the legacy `experiment` smoke runner are retained
in `reports/baseline_smoke/` and `reports/hybrid_precision/`. The original LaTeX
formulation is in `docs/mamba_gated_looped_vision.tex`; Qwen3.5-specific choices
are in the configuration files. Real GQA training and research conclusions remain
separate from these implementation checks.

## Naive GQA 100K execution

`configs/gqa_naive_100k.json` keeps the original NF4/BF16 decoder and FP32 vision
precision, microbatch one, effective batch eight, and 12,500 optimizer updates.
It disables activation checkpointing and overlaps two independent examples on
CUDA streams, accumulating gradients in the original sample order. The selected
policy requires exact multi-update and development-prediction checks plus a
real interrupted/resumed training check before submission.

```bash
.venv/bin/python scripts/run_naive_100k.py --status
```

The bounded queue waits for verified data, checks every input and the largest
new shapes, trains the first 1,024 examples, then resumes that same run to 100K.
See [docs/NAIVE_100K.txt](NAIVE_100K.txt) for the frozen protocol, stop/resume
commands, and evaluation limitations. Numerical/performance evidence is stored
under `artifacts/naive_100k_optimization/`.

The matched K=1 control uses `configs/gqa_k1_100k.json` and an isolated source
snapshot, queued after successful Naive training and evaluation. Check its queue
with `.venv/bin/python scripts/run_k1_100k.py --status`. It validates K1 numerical
and resume equivalence before training the same 100K budget. See
[docs/K1_100K.txt](K1_100K.txt) for ordering, provenance and safety checks.

References: [official checkpoint](https://huggingface.co/Qwen/Qwen3.5-2B),
[pinned Transformers](https://github.com/huggingface/transformers/tree/v5.22.1/src/transformers/models/qwen3_5),
[official GQA evaluator](https://github.com/dorarad/gqa/blob/master/evaluation/eval.py),
[official Mamba](https://github.com/state-spaces/mamba).
