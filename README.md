# MambaLoop-ViT

Does repeating pretrained vision blocks help a vision-language model answer questions about an image? This repository studies shared-weight recurrence in [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) on [GQA](https://cs.stanford.edu/people/dorarad/gqa/download.html).

The implementation covers ordinary vision LoRA fine-tuning, ungated repetition, scalar, LSTM and GRU gates, [question-conditioned visual feedback](experiments/feedback/) and [bidirectional Mamba-2 acceptance](experiments/bimamba/). The [original proposal](docs/mamba_gated_looped_vision.pdf) describes Qwen2.5-VL. The Qwen3.5 implementation below preserves the first pass and uses the question to propose a correction.

[Experiment data](results/) · [Training configurations](experiments/gru_gating/configs/) · [GRU implementation](experiments/gru_gating/gate.py) · [Earlier controls](docs/controls.md) · [LaTeX source](docs/mamba_gated_looped_vision.tex)

## Original architecture proposal

![Qwen2.5-VL-3B runs blocks 16–19 once without gating. Each additional pass proposes a residual update. Independent forward and backward Mamba-2 scans produce one scalar per patch to scale that update.](docs/figures/bimamba.png)

**Figure 1. Spatial gating in the Bi-Mamba proposal.** The first pass uses the original vision blocks. At K=1 the encoder skips refinement. Each additional pass reuses those blocks and lets the gate scale the change for each token. In panel (c), follow patch 2 through both scan directions. The two outputs for that patch are aligned before fusion. Each scan starts fresh for every image and refinement step.

[Vector PDF](docs/figures/bimamba.pdf) · [Editable PowerPoint](docs/figures/bimamba.pptx) · [GRU control](#what-the-gru-learns) · [Question-guided Bi-Mamba](#candidate-acceptance-with-bi-mamba) · [Figure sources and checks](docs/figures/)

## Results at 100K examples

On 1,000 development questions, GRU K=3 answered three more questions correctly than matched K=1 SFT. The 95% paired image bootstrap interval for that difference spans **−1.51 to +2.18 percentage points**. These measurements leave the benefit of looping uncertain.

| Vision update | K | Trainable parameters | Dev exact match | Answer NLL | Peak reserved GPU memory |
|---|---:|---:|---:|---:|---:|
| SFT | 1 | 3,145,728 | 69.3% | 0.4682 | 11.94 GiB |
| Naive | 2 | 3,145,728 | 68.3% | 0.4872 | 13.11 GiB |
| GRU | 2 | 3,507,329 | 69.5% | 0.4786 | 13.01 GiB |
| GRU | 3 | 3,507,329 | 69.6% | 0.4835 | 14.33 GiB |

All rows use the 100K checkpoint, seed 42, the same sample order, and the same PiSSA initialization for rank-8 LoRA on attention and MLP projections in all 24 vision blocks. The recurrent group covers blocks 12–19 inclusive. Naive K=2 peaked at 68.8% at 50K. Execution policies changed during training, so runtime and memory also reflect those choices.

[![Development exact match and answer NLL from 5K to 100K training examples](results/development.png)](results/development.pdf)

The development set contains 930 distinct images. Accuracy is the fraction of questions whose greedy answer matches the reference exactly after stripping generated whitespace. [Paired comparisons](results/paired.csv) resample images 2,000 times and measure uncertainty conditional on these checkpoints. There is only one training seed. The original PiSSA/GRU comparison used only the development split. The feedback experiment below also evaluates the PiSSA K=1 reference on additional questions. Earlier attention-only runs use a different adapter scope, initialization and loop window. Their [results](results/README.md) are reported separately.

## Preserving the first pass

The [feedback experiment](experiments/feedback/README.md) freezes the 100K K=1 PiSSA model. A small head reads the question and the input and output of blocks 12–19. It proposes a bounded correction for each patch. At initialization the correction is exactly zero. **Direct** applies it to the first output. **Loop** feeds it back to the original input and executes the same eight blocks again. Both heads have 738,817 trainable parameters and see the same additional training examples and localization targets.

The [evaluation plan](experiments/feedback/protocol.md) compares the two heads at a common checkpoint selected using validation loss. The [mechanism checks](experiments/feedback/diagnostics.md) test whether the question and the spatial pattern of gates affect answers. A [separate readout](experiments/feedback/readout_plan.md) tests whether the merged visual tokens encode the locations of question-relevant entities. The [new data guide](results/feedback/README.md) separates these outcomes from the original 100K trials.

On each of two sets of 8,000 questions, the primary Loop model answered two more questions correctly than Direct. Both image-level intervals include zero. A second initialization gave four fewer correct answers on the additional test-dev questions and two more on the independent validation images. Both times the one-pass Direct features were more informative for the linear foreground probe. See the [paired evidence](results/feedback/README.md) and [nine-page report in Korean](results/feedback/feedback_ko.pdf).

## What the GRU learns

![The Qwen3.5-2B control repeats blocks 12–19. At K=3 two calls to a shared GRU cell carry a separate state for patch 2 and yield two scalar gates.](docs/figures/gru.png)

**Figure 2. Depth gating in the evaluated GRU control.** The first pass is ungated. Each additional pass reuses the same transformer and adapter objects. In panel (c), patch 2 starts with zero memory and carries its own 128-dimensional state between gate calls. Each patch has a separate state. The scalar readout controls the visual update.

[Vector PDF](docs/figures/gru.pdf) · [Editable PowerPoint](docs/figures/gru.pptx) · [GRU cell and readout](experiments/gru_gating/gate.py)

```text
H = F_shared(E_pre(image))
S = 0
repeat K - 1 times:
    delta = F_shared(H) - H
    S = GRUCell(LayerNorm(W_in [H, delta]), S)
    G = sigmoid(W_out S + b)
    H = H + G * delta
visual_tokens = original_merger(E_post(H))
```

At K=2 the gate runs once. At K=3 it can use memory from the previous refinement. The implementation preserves Qwen's native position metadata and restores token order at the gate boundary.

For the trained K=2 checkpoint the gate mean was **0.1166** across 481,152 tokens. Bypassing the extra pass at inference kept 968 of 1,000 answers unchanged and reduced accuracy from 69.5% to 69.1%. Replacing the learned gate with the constant `sigmoid(−2)` preserved 127 of 128 answers in the pilot and [991 of 1,000 on the full development set](results/feedback/history/greedy/scores.csv). A separately trained constant-gate control under the same PiSSA setup would help isolate learned selectivity.

[Fixed-weight comparisons](results/feedback/README.md#does-a-trained-model-actually-use-the-extra-passes) · [Diagnostic report in Korean](results/feedback/history/loop_mechanism_ko.pdf) · [Intervention data](results/gate_k2/) · [Gate distributions](results/gate_k2/distribution.pdf) · [Analysis in Korean](reports/gru_gating/gate_collapse_100k/analysis_ko.txt)

## Candidate acceptance with Bi-Mamba

[![A first pass yields H. A question-conditioned correction either updates H directly or edits the original window input for another pass. A bidirectional Mamba-2 scan gates the resulting difference.](results/bimamba/architecture.png)](results/bimamba/architecture.pdf)

**Figure 3. Question-guided Bi-Mamba acceptance.** The question guides the proposal and also enters the frozen decoder. The first pass produces $H$ and retains its input $X$. Loop edits $X$ and runs the same eight blocks again. The [gate](experiments/bimamba/model.py) sees the resulting difference $C-H$ before deciding how much to accept for each patch. Direct is trained separately and edits $H$ in one pass.

[Vector PDF](results/bimamba/architecture.pdf) · [Editable PowerPoint](results/bimamba/architecture.pptx) · [Equations and implementation](experiments/bimamba/) · [Results](results/bimamba/)

The [experiment](experiments/bimamba/README.md) controls for the extra traversal using a one-pass candidate and for spatial mixing using a patchwise MLP. The heads contain 1,269,274 and 1,269,138 trainable parameters respectively. The original Qwen3.5 K=1 checkpoint remains frozen. All four heads completed 24,000 additional questions. The [training curves](results/bimamba/training.pdf) show the paired loss differences, mean gates and accepted changes.

On [16,346 separate GQA validation questions](results/bimamba/README.md#assessment-on-previously-unused-images), Bi-Mamba Loop answered **11,408** correctly, one fewer than Bi-Mamba Direct and five more than MLP Loop. Both paired 95% intervals include zero. The repeated path used 28.2% more vision time than Bi-Mamba Direct in the timing sample. The [gate analysis](results/bimamba/diagnosis/) explains why the learned acceptance was nearly uniform. The [earlier depth analysis](results/feedback/history/diagnosis/) separates recovering an answer after extra passes from improving on a separately trained SFT model.

## Inspect the data without a GPU

From the repository root, run the following with Python 3.11 or later. The check uses the standard library and the included CSV and JSON files.

```bash
python3 scripts/verify_results.py
```

To audit the [feedback experiment](results/feedback/) with NumPy, run `python3 -m experiments.feedback.verify`. These numerical checks need no GPU or Mamba installation. The [candidate-gate preflight](results/bimamba/) covers kernels, gradients, parameter counts and frozen-model equivalence.

[The data guide](results/README.md) covers the 11 training traces, 48 evaluations, split identifiers, 10 paired comparisons and token-level gate arrays. The [verification script](scripts/verify_results.py) recomputes accuracy from correctness indicators. The original images, question and answer text, raw prediction strings, model weights, optimizer states and private session files stay outside the repository.

## Reproduce training

The original hardware was a single 20 GiB A100 partition. The vision stack, merger, LoRA and gates use FP32 with TF32 disabled. The frozen decoder uses NF4 storage and BF16 computation. The optimizer updates vision adapters and any trainable gate through the frozen downstream computation. Each run uses an effective batch of eight, one epoch and answer-token cross-entropy.

The setup below targets Linux, Python 3.12 and CUDA 12.4. It requires Git, curl, venv support and enough space for dependencies, image data, the model and checkpoints. [Pinned sources](upstream.lock.json) and [package versions](requirements.lock.txt) record the reference environment.

```bash
bash scripts/bootstrap.sh
.venv/bin/python -m pip install -e '.[hybrid]'
.venv/bin/python -m pytest -q
.venv/bin/python scripts/fetch_checkpoint.py
.venv/bin/python scripts/fetch_gqa.py --train-size 100000 --dev-size 1000 --test-size 2000 \
  --seed 42 --output artifacts/datasets/gqa_100k --manifests artifacts/gqa_100k
```

The GQA downloader selects balanced questions, fetches the corresponding images and checks archive integrity. Use the [official dataset](https://cs.stanford.edu/people/dorarad/gqa/download.html) under its applicable terms. The older pilot uses the default 10K selection and separate directories.

Start with a single update to check memory and gradients. Resuming the same checkpoint preserves the 100K learning-rate schedule.

```bash
export PYTHONPATH=src:.
run=artifacts/gru_gating/runs/100k_seed42/k2
cfg=experiments/gru_gating/configs/gru_k2_100k.json
.venv/bin/python -m experiments.gru_gating.cli train \
  --config "$cfg" --output "$run" --stop-after-updates 1
.venv/bin/python -m experiments.gru_gating.cli train \
  --config "$cfg" --output "$run" --resume "$run/checkpoints/latest.pt"
.venv/bin/python -m experiments.gru_gating.cli evaluate \
  --checkpoint "$run/checkpoints/latest.pt" --manifest artifacts/gqa_100k/dev.jsonl \
  --role dev --output "$run/dev_manual.json"
```

Choose a fresh output directory for each condition. The same CLI supports [K=3](experiments/gru_gating/configs/gru_k3_100k.json). For K=1 and naive K=2, use `experiments.window_spectral.cli` with [the matched configs](experiments/window_spectral/configs_100k/). Keep the initial PiSSA factors alongside every adapter checkpoint so the runtime can reconstruct the residual base weights. The reference commands run serially. The original GRU runs also used [validated CUDA overlap and frozen-weight caching](reports/gru_gating/execution_optimization/comparison.json). Machine-specific deployment plans must be regenerated for new runs.

## Implementation and analysis

- [Vision wrapper](src/looped_vision/qwen35.py), [token layout](src/looped_vision/layout.py), [baseline gates](src/looped_vision/gates.py), [GRU experiment](experiments/gru_gating/README.txt)
- [Training and resume](docs/TRAINING.txt), [evaluation](src/looped_vision/evaluation.py), [PiSSA initialization](experiments/window_spectral/README.txt)
- [Loop diagnostics](reports/looping_gap/analysis_ko.txt), [LoRA diagnostics](reports/lora_diagnosis/analysis_ko.txt), [window selection](reports/window_diagnosis/analysis_ko.txt)
- [Third-party notices](THIRD_PARTY_NOTICES.txt) and [Apache 2.0 text](LICENSES/Apache-2.0.txt) for the adapted Transformers components
