# One-pass and two-pass feedback in Qwen3.5-2B

[Korean report](feedback_ko.pdf) · [Implementation and commands](../../experiments/feedback/README.md) · [Initial plan](../../experiments/feedback/protocol.md) · [Image replication](../../experiments/feedback/replication.md) · [Initialization check](../../experiments/feedback/robustness.md)

**The new feedback loop preserved performance close to a strong one-pass model. These data do not establish an accuracy benefit from the second traversal.** The one-pass correction was cheaper, had lower answer NLL on both reserved sets and yielded better linear localization scores. The modest gain of Loop over the frozen model in development includes extra training, question conditioning, added parameters and spatial supervision.

## What changed

The [old attention-only 100K comparison](../README.md) showed a 2.05 percentage point deficit for K=3 on 2,000 test-dev questions. The original K=1 and K=3 checkpoints each trained their own adapters. Under the later all-vision PiSSA configuration, naive K=2 reached 68.3% on development versus 69.3% for K=1. The earlier [GRU measurements](../gate_k2/) indicated very little spatial variation in the learned gates.

This experiment freezes that 100K K=1 PiSSA model. The question-conditioned residual head has 738,817 parameters in each trainable condition. X enters the eight shared blocks 12–19 and H is their output. The unmodified **Base** passes H on. **Direct** adds a small correction to H and **Loop** adds the correction to X before running the same blocks again. Each correction is bounded by 20% of the norm of its input patch. The bias-free direction projection starts at zero. The location readout starts with zero weights and bias. Both models match the frozen reference before training. The gated heads have identical initialization within each pair. Reverting to Base needs no retraining.

The first pair used 32,000 additional GQA training questions on images from the project's training split. Each update accumulated eight questions in the same order. All vision weights and calculations stay FP32 with TF32 off. The frozen language model uses NF4 weights and BF16 compute. The loss includes answer-token cross-entropy and a 0.05-weighted patch localization loss, available for 28,880 of the 32,000 questions. The annotations reference objects in the question or answer. At inference the model only sees the image and question. The input audit compares the pixels, masks and tokens against the single-image inference function.

Selection minimized the two arms' mean development NLL at a **common** step among 2K, 8K, 16K, 24K and 32K. The minimum occurred at 24K. Neither held-out set entered selection. A second pair used seed 43 for the head initialization and stopped at the fixed 24K step with the original schedule. Both pairs share the same pretrained and SFT weights, data and order.

[![Development loss, training loss and gate behavior](training.png)](training.pdf)

### Does a trained model actually use the extra passes?

The [Korean diagnostic report](history/loop_mechanism_ko.pdf) separates changing inference depth at fixed weights from training separate models at each depth. All interventions below use the same 1,000 development questions on 930 images. The [design](history/design.md) and [per-question scores](history/greedy/) document the conditions. A positive difference favors the second setting in the row.

| Checkpoint | Inference change | Exact match | Difference in points, paired 95% interval |
| --- | --- | ---: | ---: |
| Attention K=1 (`ak1`) | One pass → three | 70.1 → 64.0% | −6.1 [−8.51, −3.70] |
| Attention K=3 (`ak3`) | One pass → three | 63.9 → 67.1% | +3.2 [+0.70, +5.72] |
| PiSSA K=1 (`pk1`) | One pass → two | 69.3 → 66.8% | −2.5 [−4.47, −0.50] |
| PiSSA K=2 (`pk2`) | One pass → two | 68.1 → 68.3% | +0.2 [−1.78, +2.07] |
| GRU K=2 (`gk2`) | Constant gate → learned | 69.6 → 69.5% | −0.1 [−0.50, +0.30] |
| GRU K=3 (`gk3`) | Constant gate → learned | 69.8 → 69.6% | −0.2 [−0.80, +0.30] |

The K=3 attention model recovered 32 correct answers on net by using all three passes. The separately trained K=1 model still answered 30 more questions correctly. The GRU control used a constant gate of sigmoid(−2) at each extra pass. At K=2 it reproduced 991 of the 1,000 learned-gate answers. These [paired changes](history/greedy/contrasts.csv) resample images 5,000 times.

The [question-level breakdown](history/diagnosis/) shows which answers changed. Of the 99 questions the K=3 model recovered after its first pass, 84 were already correct under the separate SFT. The analysis also links a frozen visual readout to the actual VQA answers for 96 questions with an unambiguous object match.

[Aligning the merged tokens](history/alignment/generated_contrasts.csv) to the one-pass reference using ridge regression on paired training images raised unadapted K=3 accuracy from 38.4% to 57.6%. After training, the same intervention moved attention K=3 from 67.1% to 67.4% and PiSSA K=2 from 68.3% to 65.3%. This supports a mismatch at the decoder input before adaptation. The trained models show no consistent benefit from this map. The [visual probes](history/boxes/probe_contrasts.csv) test separate aspects of object, color and spatial information. These exploratory results motivated retaining the original window input in the feedback models below.

## Exact match

[![Loop compared with the paired baselines](effects.png)](effects.pdf)

The scoring rule is greedy answer text with outer whitespace stripped, compared exactly with the GQA short answer. Each question has equal weight. NLL averages the answer token losses per question, then averages across questions. The terminator contributes to the loss. These scores are for project subsets of [GQA](https://cs.stanford.edu/people/dorarad/gqa/download.html).

| Split | Head seed | Base | Direct | Loop | Loop − Direct, pp | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development, 1K | 42 | 69.30% | 70.30% | 70.20% | −0.100 | [−0.906, +0.704] |
| Development, 1K | 43 | 69.30% | 70.10% | 69.50% | −0.600 | [−1.377, +0.100] |
| Additional test-dev, 8K | 42 | 60.9875% | 61.0250% | 61.0500% | +0.025 | [−0.341, +0.398] |
| Additional test-dev, 8K | 43 | 60.9875% | 61.1500% | 61.1000% | −0.050 | [−0.375, +0.289] |
| Additional validation images, 8K | 42 | 71.8375% | 71.9125% | 71.9375% | +0.025 | [−0.275, +0.313] |
| Additional validation images, 8K | 43 | 71.8375% | 71.8250% | 71.8500% | +0.025 | [−0.250, +0.288] |

Test-dev uses 8,000 additional questions on the 386 images used by the historical 2K evaluation. Both IDs and normalized question/image pairs from the old set are excluded. The validation replication uses **one question per image** on 8,000 previously unused images. It excludes training, prior validation and test-dev images and their exact byte duplicates. These two samples estimate different quantities. We do not pool them.

The registered primary contrasts on additional test-dev are Loop minus Base and Loop minus Direct. For seed 42 their differences are +0.0625 and +0.0250 points. The paired 97.5% intervals are [−0.312, +0.435] and [−0.403, +0.450]. On the replication images the corresponding estimates are +0.100 and +0.025 points, with intervals [−0.238, +0.413] and [−0.313, +0.350]. Each interval uses 5,000 percentile bootstrap draws of **whole images**, keeping related questions and models paired. They describe evaluation sampling for the fixed checkpoints. The extra initialization covers only part of training variability.

| Split | Seed | Gains / losses vs Direct | Base NLL | Direct NLL | Loop NLL | Loop − Direct NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Test-dev | 42 | 106 / 104 | 0.615552 | 0.611056 | 0.615579 | +0.004523 |
| Test-dev | 43 | 86 / 90 | 0.615552 | 0.610714 | 0.614828 | +0.004114 |
| New images | 42 | 75 / 73 | 0.418376 | 0.416142 | 0.417240 | +0.001098 |
| New images | 43 | 62 / 60 | 0.418376 | 0.416783 | 0.417294 | +0.000511 |

On new images, Loop won with both initializations on 23 questions and Direct won with both on 26. On 148 questions a difference in correctness appeared only once. Another 12 reversed direction. The [breakdown](by_type.csv) keeps both seeds inside each image draw. Subgroups are descriptive and were examined after observing the aggregate results. See the [primary](heldout/summary.json), [replication](independent/summary.json), [second initialization](seed43/heldout/summary.json) and [second replication](seed43/independent/summary.json) records for unrounded statistics.

### Is the deeper first-pass feature useful at the same correction point?

In the [Entry control](../../experiments/feedback/entry_plan.md), the head sees the outputs of blocks 11 and 3. Loop sees the outputs of blocks 11 and 19. Both correct the input of block 12, have 738,817 trainable parameters and use the same 24K examples with seed 42. Entry executes the window once. The extra pass gives Loop access to a deeper feature before it edits the input. This comparison was specified after looking at development results and before either additional assessment.

| Split | Entry | Loop | Gains / losses | Loop − Entry, pp | Paired 95% interval | NLL difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Development](entry/dev/summary.json) | 69.4000% | 70.2000% | 12 / 4 | +0.8000 | [+0.0000, +1.6000] | +0.000347 |
| [Additional test-dev](entry/heldout/summary.json) | 61.1750% | 61.0500% | 71 / 81 | −0.1250 | [−0.4418, +0.1942] | +0.000526 |
| [New images](entry/independent/summary.json) | 71.6375% | 71.9375% | 65 / 41 | +0.3000 | [+0.0497, +0.5625] | −0.000893 |

On the new images, Loop recovered 65 errors and introduced 41. Its 95% interval excludes zero, while the 97.5% interval touches zero. The point estimate reversed on the additional test-dev questions. The two sets have distinct sampling rules. This secondary comparison offers limited evidence for using the deeper features at the window input. The less expensive Direct head remained within two correct answers of Loop on both sets.

## Where the correction went

A strong gate signal need not mean a stronger visual output. On development images the mean foreground-minus-background gate value was +0.268 for Loop and +0.290 for Direct. The relative change of the merged visual features differed by just 0.97 percentage points between foreground and background for Loop, versus 2.40 for Direct. The mean norm of the merged change relative to Base was about 8.7% for Loop and 10.0% for Direct. Most components still differed after the BF16 interface. The intervention checks are in [diagnostics](diagnostics/summary.json).

[![Box coverage, patch gates and changes at the visual output](spatial.png)](spatial.pdf)

### Reading out location without the language model

Fit one linear foreground readout per method on frozen FP32 merged tokens, using the [same held-back training subset](../../experiments/feedback/readout_plan.md), identical regularization and no coordinate features. Of 2,000 distinct selected training images outside the 24K head fit, 1,926 had usable masks. Of 8,000 additional validation images, 6,821 had eligible masks. The score is the mean within-image probability of ranking foreground above background with fractional coverage weights and half credit for ties.

| Head seed | Base AUC | Direct AUC | Loop AUC | Loop − Direct | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.727026 | 0.731823 | 0.727248 | −0.004575 | [−0.005226, −0.003941] |
| 43 | 0.727026 | 0.731551 | 0.727757 | −0.003794 | [−0.004405, −0.003187] |

The extra traversal retained little of Direct's increase in linearly readable location information. This is compatible with a spatial correction being spread or transformed by the repeated layers. The paired result does not isolate which transformer operations caused the change. These [probe scores](readout/summary.json) use additional supervision and question-conditioned features. They cannot establish improved general image recognition.

### How far does an update travel?

A [development diagnostic](../../experiments/feedback/transport_plan.md) restricted the input correction to the quarter of patches with the largest gates, without consulting annotations. After block 19, the other three quarters accounted for **41.96% and 45.65%** of the squared change in hidden states for the two head seeds. Holding every attention residual at its first-pass value kept the unmarked patches exactly unchanged through the repeated window. This identifies attention as the path for the spread in this intervention.

We then kept the full learned input correction and independently held attention, the MLP or both at their first-pass contributions within the eight blocks. The final four blocks and merger ran normally. The AUC below measures how well the **size of the change** in each merged token ranks question-relevant locations on 902 usable examples. This is separate from the fitted linear readout above. Answer scores use all 1,000 questions.

| Seed | Held contribution | Change-map AUC | Foreground gap, pp | Exact match | NLL |
| ---: | --- | ---: | ---: | ---: | ---: |
| 42 | None | 0.5761 | 0.97 | 70.2% | 0.46793 |
| 42 | Attention | 0.6338 | 1.51 | 70.1% | 0.46812 |
| 42 | MLP | 0.5799 | 0.38 | 69.7% | 0.46848 |
| 42 | Both | 0.6087 | 0.35 | 69.5% | 0.46823 |
| 43 | None | 0.5883 | 1.54 | 69.5% | 0.46705 |
| 43 | Attention | 0.6470 | 2.32 | 69.3% | 0.46772 |
| 43 | MLP | 0.6110 | 0.83 | 69.8% | 0.46828 |
| 43 | Both | 0.6564 | 0.67 | 69.4% | 0.46804 |

Holding attention increased AUC by 0.0577 [0.0519, 0.0634] and 0.0587 [0.0528, 0.0648]. Exact match moved by −0.1 [−0.80, +0.60] and −0.2 [−0.81, +0.40] points. The [paired 95% intervals](transport/summary.json) describe the same development examples. The intervention affects both the marked patches and their neighbors. It shows how attention distributes the update. The evidence does not establish that this spread caused the original accuracy gap.

### Development-only interventions

The [spatial resampling experiment](views_dev/summary.json) achieved 70.2% and the [two-scale version](scales_dev/summary.json) achieved 70.5%. [Reallocating the correction after the repeated blocks](exit_dev/summary.json) produced 69.7% despite stronger foreground contrast. None cleared its specified criteria. We stopped those variants at development. The [candidate-gate study](../../experiments/bimamba/) separately learns acceptance after the candidate using a new assessment split.

## Cost and reproducibility

| Model | Block visits | Median image encode | Mean visual GFLOP | Median native generation |
| --- | ---: | ---: | ---: | ---: |
| Base | 24 | 46.40 ms | 346.41 | 342.40 ms |
| Direct | 24 | 47.73 ms | 346.87 | 336.42 ms |
| Loop | 32 | 62.97 ms | 459.65 | 349.19 ms |

[Timing](cost/summary.json) covers 64 development questions after warm-up on one 20 GiB A100 partition. Each call encodes the image afresh with cached geometry. Vision times use the median of three runs per question. Native greedy generation includes a fresh vision pass and excludes image decoding and tokenization. Its runtime varies with answer length. FLOP counts omit elementwise work, normalization and language operations.

The primary pair took about 4.3 hours of logged updates, with a sampled device peak of 15.34 GiB. The [numerical controls](checks/) include the original Qwen comparison, decoder graph checks and an optimizer resume test. The [adapter check](checks/suite_checks.json) matched all 96 pairs of FP32 visual outputs and generated token sequences across six paths on 16 development questions. During seed 43 a server interruption required restarting from the 12K checkpoint and replaying 48 logged steps. Losses, reported gradient norms and other numerical fields matched exactly, excluding timing and memory. The training budget counts each question once. Pre-interruption decoder replay counters were lost. See the [recovery data](seed43/run/interruption.json).

From the project root, run `python -m experiments.feedback.verify` with NumPy. This recomputes tables, selection, consistency, costs and intervals from recorded numerical traces. The [runbook](../../experiments/feedback/README.md) covers training, data preparation and portable inference. The released files contain no source images, raw questions, reference answers or generated strings. GPU predictions require the separate data, model and adapters.
