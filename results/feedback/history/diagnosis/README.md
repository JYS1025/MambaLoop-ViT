# Where the additional passes helped

This retrospective analysis joins [existing greedy answers](../greedy/), [visual probes](../boxes/) and answer losses from the **same fixed checkpoints**. No model was selected, retrained or modified for these comparisons. The development set has 1,000 GQA questions on 930 images. The attention-only pair uses blocks 12–15 and rank-8 attention LoRA there. The PiSSA family uses blocks 12–19 and rank-8 attention and MLP adapters across all 24 blocks. Each run saw 100,000 training questions. Window, trainable layers, initialization and data order changed between families.

## Three answers to the same question

For every row, **A** is the separately trained single-pass control, **B** is the recurrent model stopped after one pass, and **C** is the same recurrent model at its trained depth. B is an intervention on a model trained with a final-answer loss. A and B use different weights.

| Run | A | B | C | B wrong, C correct | Of those, A correct | Of those, A wrong | B correct, C wrong | C − A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Attention K=3 | 701 | 639 | 671 | 99 | 84 | 15 | 67 | −30 |
| PiSSA K=2 | 693 | 681 | 683 | 48 | 31 | 17 | 46 | −10 |
| PiSSA GRU K=2 | 693 | 691 | 695 | 12 | 5 | 7 | 8 | +2 |
| PiSSA GRU K=3 | 693 | 705 | 696 | 6 | 3 | 3 | 15 | +3 |

In the first row, A to B loses 62 correct answers on net. B to C regains 32. Relative to A, the final model gains 28 and loses 58. Of the 28 gains, 13 were already correct on the recurrent model's first pass and 15 appeared later. Only 15 of the 99 B-to-C gains also fixed a mistake by A. A separate 2,000-question [test-dev comparison](../accuracy.csv) has 69 gains and 110 losses against A. The two datasets were reused for earlier analyses.

Running the single-pass attention model three times reduces accuracy by 6.1 percentage points. Doing so with the model trained for three passes improves it by 3.2 points. The resulting **9.3-point interaction** has a paired 95% interval of [5.86, 12.75]. It measures how the effect of inference depth depends on training. It does not estimate the share of training spent compensating for drift. The net comparison of independently trained models remains −3.0 points. For GRU K=3, even the small positive difference against A coexists with a loss of nine correct answers when moving from B to C.

Reconstruct [counts](changes.csv) from [triples](triples.csv) by reading each three-bit suffix in A, B, C order, with one for correct. For example, `abc_101` is a recovery that A also got right. Join the [greedy files](../greedy/) by question and image IDs as strings, preserving leading zeroes. Use column `k1_correct` in both files for A and B, and the trained-depth column for C. The controls are `ak1` for `ak3`, and `pk1` for `pk2`, `gk2` and `gk3`.

## What changed in the answer loss

The [per-question losses](losses.csv) include the trained-depth first-token and end-token losses for each adapted model. For every question, divide each token's loss difference by the number of content tokens plus one. Subtract the first and end contributions from the full mean loss difference for the remaining content contribution. Average questions equally. In the attention pair, the first token accounts for +0.02593 of the +0.02659 total gap. Exactly 810 reference answers have one content token. [Formatting changes](wording.csv) did not remove the accuracy deficit. [Final-checkpoint train and development comparisons](train_comparisons.csv) use separate samples of 1,000 questions each.

The [length and direction table](length_direction_nll.csv) compares a single pass with full recurrence under each set of weights. Keep each token's first-pass direction and substitute the final length, or keep the first-pass length and substitute the final direction. Rerun the unchanged tail and decoder. For the unadapted model the direction substitution alone raises loss by 0.6247 even at the original length. With attention K=3 training the same change lowers loss by 0.0816. Each `_avg` contrast averages the two possible orders of changing length and direction, splitting the interaction equally. This accounting does not identify a unique causal share.

## Can better visual classification explain better answers?

The [stage comparisons](stage_contrasts.csv) use a separate fitted linear readout per model and stage. On 7,212 known object boxes in 923 development images, the PiSSA K=2 advantage over K=1 is +9.18 points at the last vision block and −0.12 after the merger. The gap shrinks by 9.30 points [7.90, 10.72]. **Both models have higher absolute object accuracy after merging.** With the K=1 readout held fixed, the K=2 difference at the last block is −2.72 points. Pooling, channel dimensions and readout weights differ across stages. The results depend on how the representation is read.

For a closer comparison, retain a question only if its answer annotation names one distinct object ID, its box has a class among the 50 training-defined classes, and the annotated class name exactly equals the answer. This leaves 96 questions on 96 images. The [binary outcomes](objects96.csv) use the existing ridge readout with penalty multiplier 0.1. `shared`, `last` and `merged` use the true box for pooling. Only `vqa` is ordinary generation without boxes. See the [original measurement design](../design.md).

| PiSSA comparison | K=1 correct | K=2 correct | Gains / losses | Difference in points | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Final vision block, object classification | 23 | 43 | 23 / 3 | +20.83 | [+11.46, +30.21] |
| Merged features, object classification | 59 | 64 | 8 / 3 | +5.21 | [−1.04, +11.46] |
| Generated answer | 67 | 57 | 2 / 12 | −10.42 | [−17.71, −3.13] |

Of the 23 new correct final-block classifications, the K=1 model already answered 20 questions correctly. One of those answers was lost. Neither model answered the other three correctly. All eight merged-readout gains left VQA correctness unchanged. With only two VQA gains in the entire subset, the limited overlap cannot establish independence. [Cross-tabulation](objects96_cross.csv) and [intervals](objects96_intervals.csv) use the same matched questions.

The [question-type interaction](interaction.csv) is larger on development than on test-dev. For 298 eligible open relation questions, an [oracle exchange of merged tokens](attributions.csv) attributes +0.02673 of the attention pair's +0.07928 NLL gap to answer-region tokens. An equal-size region sampled outside the answer box contributes +0.00119. The difference is +0.02555 [0.00270, 0.05055]. The analogous PiSSA interval includes zero. These labels only enter retrospective diagnostics.

## Uncertainty

[Paired intervals](paired_intervals.csv) are 2.5th and 97.5th percentiles from 5,000 bootstrap resamples of whole images. Keep models paired, count each question once per sampled copy of its image and use NumPy's default random generator with seed 42 and sorted string image IDs. The older [accuracy table](../accuracy.csv) used 2,000 draws, which explains small endpoint differences. These exploratory intervals exclude training-seed variability and have no adjustment for the many diagnostics. The small object subset cannot represent the entire benchmark.
