# Candidate-gated feedback on Qwen3.5-2B

The [protocol](protocol.md) fixes two comparisons on the same questions. Does another call to blocks 12–19 help under a bidirectional Mamba-2 gate? Does a spatial gate improve on a closely sized patchwise MLP when both use the second pass? These contrasts use **Bi-Mamba Direct** and **MLP Loop** respectively. [The encoder measurement](probe_plan.md) evaluates the outputs before language decoding.

[![The corrected input traverses the same frozen window. Mamba accepts a fraction of the resulting candidate difference.](../../results/bimamba/architecture.png)](../../results/bimamba/architecture.pdf)

**Figure 3. Question-guided Bi-Mamba acceptance.** Loop and Direct use separate training runs. Each patch receives one scalar after the candidate has been computed. Patch 2 is highlighted to show how the two directions align.

[Vector PDF](../../results/bimamba/architecture.pdf) · [Editable PowerPoint](../../results/bimamba/architecture.pptx) · [Figure sources and checks](../../docs/figures/)

## How this differs from the initial proposal

The [original formulation](../../docs/mamba_gated_looped_vision.pdf) proposed repeating a transformer window on its own output. We observed substantial drift under unadapted repetition. Here the Qwen3.5 tower first computes $H=F(X)$, where $X$ is the input to block 12. A small proposal network reads $X$, $H$ and the standalone question embeddings. Let $P$ denote its hidden states, $D=0.2\tanh(W_d P)$ the proposed direction and $s(\cdot)$ the per-patch RMS over channels. The [direction projection](../feedback/encoder.py) has no bias and its weights start at zero. The [acceptance readout](model.py) starts with zero weights and bias $-2$, so the gate initially accepts about 11.9% of a zero correction.

| Method | Candidate $C$ | Total block calls |
| --- | --- | ---: |
| Frozen K=1 | $H$ with no gate | 24 |
| Direct | $H+s(H)D$ | 24 |
| Loop | $F(X+s(X)D)$ | 32 |

The new acceptance network sees the **realized** candidate difference $C-H$. Its input is
$Z=\mathrm{LN}(W[H/s(H); (C-H)/s(H)]+b+P)$. A pair of independent Mamba-2 blocks processes the restored raster sequence forward and backward. The two outputs are aligned, concatenated and projected, followed by LayerNorm and a scalar sigmoid readout. Each patch in the original Qwen order then receives $H+G(C-H)$. The merger and decoder run once. There is no image-dependent state carried across samples. In this study K=2 always means two visits to the selected eight blocks.

The proposal comes from [the first feedback study](../feedback/README.md). That study applies a localization gate **before** the candidate. Here an auxiliary patch classifier provides the same supervision to the shared representation while the acceptance readout learns through the answer-token loss. The MLP comparator replaces the two scans with independent 128→456→128 GELU projections. Every other trainable component has the same initialization. The first output of every model equals the frozen reference. After training, bypassing the modules recovers that reference.

## Which parts have prior evidence?

| Study | What changes with depth | What this experiment tests |
| --- | --- | --- |
| [Vision-MoR, AAAI 2026](https://doi.org/10.1609/aaai.v40i6.42471) | A shifted-window router assigns recursion depth to individual patches. Patches can exit early. | All patches complete the second traversal in Loop. The gate controls how much of the computed change to accept. Closing it saves no block calls. |
| [LoopLook, Sections 3–4 and Appendix D](https://arxiv.org/html/2610.30824v1) | A question, a visual summary and the loop index modulate the shared window. An exit head selects a depth and a router combines states per token. | Direct and Loop learn separate question-conditioned heads with a common training budget. The vision weights are fixed and there is no adaptive stopping. |
| [LoopUS, equations 3–5](https://arxiv.org/pdf/2605.11011#page=4) | A pretrained language model interpolates the current state with a recurrent proposal using a residual-dependent decay per token and channel. | Independent forward and reverse Mamba-2 scans mix visual patches before predicting one scalar per patch. The MLP control has 136 fewer parameters per head. |

[LoopLook Table 5](https://arxiv.org/html/2610.30824v1#S4.T5) reports a three-benchmark mean of 68.5 for the full Qwen2.5-VL-3B model and 64.1 for a separately trained one-pass model with question modulation. The fixed-depth rows keep the full model weights and vary only the inference budget. The study trained visual LoRA and new modules on 100K Visual CoT examples. Its 4.4-point difference cannot be used as an expected GQA exact-match gain for a frozen Qwen3.5-2B tower.

## Dependencies and inference

The core project and CPU tests do not load any Mamba kernels. The tested optional environment uses CPython 3.12, Linux x86-64, PyTorch 2.6.0+cu124 with the old C++ ABI and Triton 3.2.0. Start from the [project environment](../../README.md#reproduce-training). Install the two optional wheels separately. The [installer](../../scripts/install_mamba2.py) checks SHA-256 before installation and uses no dependency resolver. The source is the official [state-spaces/mamba release](https://github.com/state-spaces/mamba/releases/tag/v2.3.2.post1). It requires no changes to Transformers. The experiment uses PyTorch's depthwise convolution and the official SSD kernels with `use_mem_eff_path=False`. Leave the optional `causal-conv1d` extension out of this environment.

```bash
python scripts/install_mamba2.py
export PYTHONPATH="$PWD:$PWD/src:$PWD/artifacts/bimamba/packages"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false
export TRITON_F32_DEFAULT=ieee MAMBA_DETERMINISTIC=1
python -m experiments.bimamba.inference image.jpg "What is on the table?" \
  --bundle suite --model-path artifacts/checkpoints/Qwen3.5-2B --arm all
```

The bundle is the extracted adapter suite, including `acceptance.json` and `acceptance.safetensors`. The original Qwen folder must include the revision metadata from the project downloader. The `all` option prints seven answers in one process. To answer once, specify `bimamba_loop`, `bimamba_direct`, `mlp_loop`, `mlp_direct`, `loop`, `direct` or `base`. The original three choices and the two MLP paths can also load without Mamba. Inputs are limited to one local still image and one question. No annotation files are used in this path.

### Why the installer loads a subset

The official wheel labeled for the old C++ ABI imports an unrelated Mamba-1 CUDA binary at package startup. On the experiment host the binary expected a C++11 string symbol in `c10::Warning` that the pinned PyTorch library did not provide. The installer extracts the official Mamba-2 implementation and its Python/Triton dependencies, retaining their license. A local top-level initializer exposes only `Mamba2`. All 20 source files under that initializer match the wheel byte for byte. The pinned PyTorch installation stays unchanged. This dedicated directory supports the gate experiment only.

## Reproduce training and evaluation

The training path assumes the original frozen 100K PiSSA base, its initialization cache, matching GQA files and the [first feedback study](../feedback/README.md) with its selected 24K heads. Run the first study's independent image preparation before the additional reserve. The extra exported controls also require the completed seed-43 and Entry runs. The paths and checksums target this study. Independent runs need their own directories and input checksums.

```bash
python -m experiments.bimamba.prepare --prior artifacts/feedback/extra_images \
  --target artifacts/bimamba/data
python -m experiments.feedback.prompt_audit reserve --data artifacts/bimamba/data \
  --output artifacts/bimamba/reserve_inputs.json
python -m experiments.bimamba.preflight
lengths="166 165 167 169 168 170 162 171 163 164 161 172 173 174 175 176 180 179 177 181 160"
python -m experiments.bimamba.train bimamba --replay $lengths
python -m experiments.bimamba.train mlp --replay $lengths
python -m experiments.bimamba.evaluate dev
python -m experiments.bimamba.portable
python -m experiments.bimamba.profile
python -m experiments.bimamba.profile --bundle artifacts/bimamba/suite
python -m experiments.bimamba.evaluate reserve --shard-size 384
python -m experiments.bimamba.probe
```

* Each training process updates a pair of heads independently with the same 24,000 questions, order, learning rates and fixed optimizer budget. Leave the 32K schedule unchanged. The first run's validation selection does not select any of these four heads.
* The training script saves the latest optimizer and RNG states every 50 updates. Use `--resume` with the same method for recovery. Omit `--replay` for ordinary forward and backward calls. The decoder remains frozen and differentiable. Exact-shape replay checks both losses and visual gradients against the native decoder.
* The GPU preflight checks independence and causality in both directions on 143 positions spanning a 128-position chunk boundary. It compares outputs and derivatives to an explicit recurrent reference, checks exact initialization through the native merger, then fits one example for eight updates per path. The separate CPU unit tests exercise non-square patch layouts, the 2×2 merge permutation, head gradients and paired statistics.
* On the 1,000 development questions, three interventions hold the trained Bi-Mamba Loop candidate fixed. The planned diagnostic is a paired change in answer NLL. The reserve evaluation compares all seven models on the **same** 16,346 questions from 1,304 remaining validation images. Whole-image bootstrap resampling preserves question clusters. Greedy exact match strips outer whitespace. Mean answer NLL is the mean of per-question answer-token cross-entropies. These are project subset metrics.
* Use `--resume` with the original shard size for an interrupted evaluation. Completed shards store numerical scores only. The same-image diagnostic runs after VQA. Its masks include annotated entities from questions and short answers. They enter only the probe fit or scoring stages.

### Numerical audit of the reported comparisons

Use the version of the audit that covers the main evaluation and the same-image probe. The later verifier on the main branch also requires results for a separate location intervention that has not run. From a Git checkout with commit [4eba4b4](https://github.com/JYS1025/MambaLoop-ViT/tree/4eba4b436737e5b3aacc4f96ed424e74f4766c9b) available, the following reads the current results and runs the earlier verifier in a temporary directory. It requires NumPy and no GPU.

```bash
root="$PWD"
audit=$(mktemp -d)
git archive 4eba4b436737e5b3aacc4f96ed424e74f4766c9b experiments | tar -x -C "$audit"
(cd "$audit" && PYTHONPATH= python3 -m experiments.bimamba.verify \
  --folder "$root/results/bimamba" --prior "$root/results/feedback")
```

The audit checks sample identities, recorded predictions, paired estimates, training traces, export checks, timing and the same-image readout. The [retrospective analysis](../../results/bimamba/diagnosis/) explains its additional calculations separately. Numerical records alone cannot reproduce CUDA inference.

### Additional development diagnostics

After observing little patch-to-patch gate variation in the first 16K training examples, we added two descriptive measurements before scoring the trained heads. For each intervention we count how often the full merged BF16 tensor is identical to the unmodified tensor, and how often the greedy answer string changes after whitespace trimming. Comparing the strings detects changes between two incorrect answers as well. Only equality flags, token counts and scores are retained. These checks use the development split only. The fixed assessment, loss, checkpoints and primary comparisons in the [original plan](protocol.md) are unchanged.

The separate [location check](location_plan.md) remains on hold. It would redistribute a fixed total squared update across patches using a location prediction. None of the reported scores uses that intervention.
