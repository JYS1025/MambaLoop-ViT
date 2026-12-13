# Bi-Mamba candidate acceptance

[Method and inference](../../experiments/bimamba/README.md) · [Evaluation plan](../../experiments/bimamba/protocol.md) · [Same-image question checks](../../experiments/bimamba/probe_plan.md) · [Korean diagnostic report](diagnosis_ko.pdf) · [Numerical audit](../../experiments/bimamba/README.md#numerical-audit-of-the-reported-comparisons)

[![Candidate generation and patch acceptance](architecture.png)](architecture.pdf)

**Figure 3. Question-guided Bi-Mamba acceptance.** Loop and Direct use separate training runs. Each patch receives one scalar after the candidate has been computed. Patch 2 is highlighted to show how the two directions align.

[Vector PDF](architecture.pdf) · [Editable PowerPoint](architecture.pptx) · [Figure sources and checks](../../docs/figures/)

## Assessment on previously unused images

**One answer separated Bi-Mamba Loop and Bi-Mamba Direct.** On 16,346 questions from 1,304 GQA validation images, the repeated path corrected 166 errors by Direct and introduced 167. Both models used the same frozen 100K PiSSA checkpoint. Direct applied a learned correction to the window output. Loop corrected the input, then ran the shared eight blocks again. Each head was trained separately. This comparison includes where the correction enters the window.

[![Paired differences in accuracy and answer loss on the additional validation images](effects.png)](effects.pdf)

| Model | Correct | Exact match | Answer NLL | Vision blocks |
|---|---:|---:|---:|---:|
| Frozen K=1 | 11,394 | 69.705% | 0.454743 | 24 |
| Earlier Direct | 11,401 | 69.748% | 0.452936 | 24 |
| Earlier Loop | 11,403 | 69.760% | 0.452941 | 32 |
| MLP Direct | 11,400 | 69.742% | 0.453562 | 24 |
| MLP Loop | 11,403 | 69.760% | 0.452835 | 32 |
| Bi-Mamba Direct | 11,409 | 69.797% | 0.452625 | 24 |
| Bi-Mamba Loop | 11,408 | 69.791% | 0.452680 | 32 |

Each [primary comparison](../../experiments/bimamba/protocol.md) subtracts the control from Bi-Mamba Loop. Accuracy differences are percentage points. Lower NLL is better.

| Control | Gains / losses | Accuracy | Paired 95% | Paired 97.5% | NLL difference |
|---|---:|---:|---:|---:|---:|
| Bi-Mamba Direct | 166 / 167 | −0.006 | [−0.228, +0.220] | [−0.264, +0.262] | +0.000055 |
| MLP Loop | 171 / 166 | +0.031 | [−0.195, +0.262] | [−0.225, +0.288] | −0.000155 |

The [per-question scores](reserve/answers.csv) give equal weight to each question. The [summary](reserve/summary.json) uses 5,000 paired bootstrap samples of whole images. Both primary accuracy intervals include zero. The NLL differences between the two primary pairs are also uncertain. Compared with frozen K=1, Loop and Direct both lowered NLL by about 0.0021. The lower loss alone does not identify an effect of the extra pass. The [diagnostic breakdown](diagnosis/) shows where gains and losses offset one another.

The repeated Bi-Mamba path took **28.2% more vision time** than Direct on the development timing sample. These results give little evidence of an accuracy return on that extra computation. The uncertainty intervals describe this image sample at fixed seed-42 weights. They do not cover new training runs. This is a project subset, separate from the development, earlier validation and test-dev comparisons.

The first assessment process stopped before saving its first shard. The completed run used 384 questions per shard, with 43 checked shards and a shorter final shard. Question order, model weights, arithmetic and scoring stayed fixed. The original one-pass and repeated candidates are evaluated only at the specified depths. Stability at higher depths remains untested for Bi-Mamba.

## Does the visual output identify the region relevant to a question?

We used the [planned same-image comparison](../../experiments/bimamba/probe_plan.md). A linear readout sees only the FP32 visual tokens leaving the merger. Higher AUC means it more often ranks a question-relevant position above background. Fit a separate readout to each frozen system using the same [1,926 eligible training images](probe/fit.csv), outside the 24K head fit. No annotation enters the visual pathway at assessment. The readout has no effect on the generated answers.

On the evaluation side, 14,615 questions on 1,198 images had usable masks and another eligible question on the same image. The alternate question comes from a fixed cyclic permutation within the image. Compare each prediction with the original question's mask in both cases. Average within each image, then give the images equal weight.

| Model | Matched AUC | Other question | Matched − other | Paired 95% interval |
|---|---:|---:|---:|---:|
| Frozen K=1 | 0.731108 | 0.731108 | 0.000000 | [0.000000, 0.000000] |
| Earlier Direct | 0.735223 | 0.731893 | +0.003330 | [+0.003097, +0.003564] |
| Earlier Loop | 0.731074 | 0.730981 | +0.000093 | [+0.000013, +0.000174] |
| MLP Direct | 0.732198 | 0.732171 | +0.000027 | [−0.000017, +0.000072] |
| MLP Loop | 0.735624 | 0.732553 | +0.003071 | [+0.002822, +0.003320] |
| Bi-Mamba Direct | 0.749180 | 0.731051 | +0.018129 | [+0.017094, +0.019191] |
| Bi-Mamba Loop | 0.733051 | 0.731423 | +0.001628 | [+0.001476, +0.001782] |

The [question effect](probe/summary.json) for Bi-Mamba Loop is smaller than for Bi-Mamba Direct by 0.016501 [0.015558, 0.017500]. It is smaller than for MLP Loop by 0.001443 [0.001233, 0.001651]. The repeated Bi-Mamba model does encode a detectable question-dependent signal. Much more of that signal is linearly accessible in the Direct model. MLP shows the opposite ordering, which argues against a universal effect of recurrence.

The [per-question rankings](probe/ranking.csv) and [answer breakdown](diagnosis/#did-localization-track-the-answers) separate two outcomes. A stronger location readout did not provide a corresponding net accuracy advantage. These measurements cannot isolate a single block as the cause or establish a loss of general visual information.

## Verified inputs and implementation

The [GPU preflight](preflight.json) used Qwen3.5-2B on a 20 GiB A100 partition with FP32 vision and a frozen NF4/BF16 decoder. The actual head sizes are 1,269,274 parameters for the bidirectional Mamba-2 model and 1,269,138 for the MLP. Both one-pass and repeated candidates reproduce the native output at initialization. Changing the second image in a batch left the first sequence unchanged. Both directional modules received gradients and updated during the single-example fit.

The largest absolute difference against an explicit sequential calculation was 4.77 × 10⁻⁷. The largest relative L2 gradient error, checked across the input and individual parameter tensors, was 1.89 × 10⁻⁶ or less. The [module hashes](official_modules.json) identify the 20 unmodified Python/Triton sources extracted from the [pinned release](official_wheel.json). See the setup guide for the Mamba-1 binary compatibility issue.

The [additional split](selection.json) covers 16,346 questions on 1,304 previously unused validation images. Each [input comparison](reserve_inputs.json) checks that full evaluation constructs the same prompt and pixels as the label-free API. Ground-truth answers enter scoring only. No GQA images, raw questions or reference strings are published here.

## Development diagnostics

Each row uses the same 1,000 questions on 930 images. The first three models reproduce the [earlier comparison](../feedback/README.md) and provide context. They use the frozen checkpoint or the earlier feedback head. The four new heads use the same 24K training prefix. The new gate scales the candidate after the pass.

| Method | Correct | Exact match | Answer NLL | Mean gate | Mean patch SD | Accepted change |
|---|---:|---:|---:|---:|---:|---:|
| Frozen K=1 | 693 | 69.3% | 0.468231 | — | — | — |
| Earlier Direct | 703 | 70.3% | 0.466775 | — | — | — |
| Earlier Loop | 702 | 70.2% | 0.467933 | — | — | — |
| MLP Direct | 702 | 70.2% | 0.470081 | 0.02740 | 0.105241 | 0.26% |
| MLP Loop | 701 | 70.1% | 0.465167 | 0.71328 | 0.000035 | 10.47% |
| Bi-Mamba Direct | 699 | 69.9% | 0.467519 | 0.68954 | 0.000482 | 5.63% |
| Bi-Mamba Loop | 696 | 69.6% | 0.466249 | 0.42640 | 0.000386 | 5.15% |

The [paired scores](dev/answers.csv) give Bi-Mamba Loop six gains and nine losses against Bi-Mamba Direct, a difference of −0.30 percentage points. Against MLP Loop it gained six and lost eleven, a difference of −0.50 points. Both [95% intervals](dev/summary.json) include zero. The development set has been used repeatedly for analysis. The separate assessment uses different images.

[![First four development examples. Only MLP Direct shows pronounced spatial contrast in these maps.](acceptance.png)](acceptance.pdf)

The [maps](dev/maps.json) show the first four examples in manifest order. Every panel uses the same 0–1 scale. The nearly flat colors reflect measured values. Across all 1,000 questions both Loop models have within-image gate SD below 0.001 on every example. Bi-Mamba Loop's image-level means range from 0.42577 to 0.42664.

### Does the patch pattern change answers?

The following tests keep the trained Bi-Mamba Loop candidate fixed. Mean replaces its gate with the average over that image’s patches. Shuffled permutes the inputs to both scans, then inverts the permutation. Full accepts the entire candidate. Positive NLL changes mean higher loss. Each interval uses 5,000 paired resamples of images.

| Intervention | Change in NLL | 95% interval | Answers changed | Gained / lost |
|---|---:|---:|---:|---:|
| Mean | +0.000197 | [−0.000879, +0.001304] | 8 | 1 / 3 |
| Shuffled | +0.000103 | [−0.000981, +0.001228] | 9 | 3 / 4 |
| Full | −0.000222 | [−0.003057, +0.002798] | 34 | 11 / 8 |

The [planned measurement](../../experiments/bimamba/protocol.md) was NLL. The answer changes and input equality checks are [exploratory](../../experiments/bimamba/README.md#additional-development-diagnostics). In every intervention, at least one value in the merged BF16 input changed for every question. Replacing the gate by its image mean preserved 992 of 1,000 decoded answers. A complete loss of the intervention at BF16 conversion cannot explain this agreement. The results provide little evidence that spatial variation in the trained gate helped answers. They leave open a role for the candidate itself and for the overall update scale.

## Training behavior

All four heads saw the same 24,000 questions in the same order, at eight questions per optimizer update. The frozen starting point was the 100K K=1 PiSSA checkpoint. Each run stopped after 3,000 updates on the common 32K learning rate schedule. The two mixers differ by 136 parameters. All other initial head tensors match. Both mixer branches had nonzero gradients from step 3 through step 3,000 in all four heads.

[![Training losses, paired differences, mean gate and accepted changes for the four heads](training.png)](training.pdf)

The first numeric column averages training NLL over the full trajectory. The other columns average questions 22,401–24,000 of that trajectory. Gate SD measures variation **between patches in the same image** for a given question. Change magnitudes compare each patch’s candidate or accepted change with the norm of its first-pass state before averaging. These are training measurements taken as the weights evolved.

| Gate and path | Training NLL | Gate mean | Gate SD | Candidate change | Accepted change |
|---|---:|---:|---:|---:|---:|
| MLP Direct | 0.451604 | 0.0271 | 0.10327 | 7.60% | 0.26% |
| MLP Loop | 0.451192 | 0.6971 | 0.00004 | 14.55% | 10.14% |
| Bi-Mamba Direct | 0.451071 | 0.6810 | 0.00051 | 8.16% | 5.56% |
| Bi-Mamba Loop | 0.452073 | 0.3916 | 0.00115 | 12.11% | 4.74% |

Both Loop heads applied appreciable updates despite little patch-to-patch variation in the acceptance scalar. A nearly uniform gate can still yield spatially varying updates because each patch has a different candidate. Training loss alone cannot establish an advantage on unseen images.

The [MLP pair](mlp/updates.jsonl) used 3.30 hours of logged updates with a PyTorch peak reservation of 10.94 GiB. The [Bi-Mamba pair](bimamba/updates.jsonl) used 3.66 hours and 10.80 GiB. Each duration covers both heads together. Peak reservation excludes allocations outside PyTorch.

### Interrupted training and verification

The first Bi-Mamba process received SIGTERM after update 164. The last saved checkpoint was step 150, or 1,200 questions. The restart kept the first 150 log records byte for byte. All 14 re-executed updates reproduced every logged numerical field except time and memory. They count only once. The first process did not write its final decoder counters.

We independently ran the first 1,200 questions again from initialization. All 150 numerical update records, head tensors, optimizer states and RNG states matched the saved checkpoint and original trajectory exactly. [The first session record](bimamba/session_000000_001200.json) explicitly identifies that independent run as the source of the prefix memory and decoder counters. [The second session](bimamba/session_001200_024000.json) covers the actual resumed run. Reported training time uses the original trace and excludes the duplicate work. The [offline verifier](../../experiments/bimamba/verify.py) checks both comparison digests against the released log.

## Compute and exported weights

We timed all seven models on the same first 64 development questions after four warmup examples. The [timing table](cost/timings.csv) uses fresh image features. The vision column is the median across questions of three synchronized runs per question. Generation covers an image encode and greedy decoding, excluding input processing. The median answer length was four tokens in every condition.

| Method | Vision ms | Generation ms | Partial vision GFLOP |
|---|---:|---:|---:|
| Frozen K=1 | 45.34 | 332.55 | 352.10 |
| Earlier Direct | 46.64 | 323.30 | 352.57 |
| Earlier Loop | 60.98 | 338.00 | 467.21 |
| MLP Direct | 48.13 | 324.87 | 353.12 |
| MLP Loop | 62.50 | 340.38 | 467.76 |
| Bi-Mamba Direct | 50.72 | 327.54 | 353.11 |
| Bi-Mamba Loop | 65.02 | 345.25 | 467.75 |

Bi-Mamba Loop took 28.2% longer in the vision path than Bi-Mamba Direct and 4.0% longer than MLP Loop in this sample. The [operation counts](cost/summary.json) include dense projections, patch convolution, LoRA and attention matrix products. They omit the SSD kernels, Mamba depthwise convolution, elementwise operations and decoder. Small differences in end-to-end latency need repeated measurements.

One profiling attempt received SIGTERM after the 16-question progress marker. The table uses a complete fresh run. All 112 feature and token signatures from the interrupted attempt matched the new run. Loading the [exported adapters](acceptance.json) in a clean process also reproduced every [FP32 merger and greedy token signature](cost/verification.json) across seven methods and 16 development questions.
