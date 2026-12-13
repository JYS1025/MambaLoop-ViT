# Mechanism checks on the development split

These secondary analyses use the same common checkpoint as the main [comparison](protocol.md). They do not enter model selection. All changes below are inference interventions. Answer NLL and accuracy refer to the entire VLM. The spatial tests inspect the visual branch directly.

## Does the second pass use the question and the gate?

For each of the 1,000 validation questions, keep the image and decoder prompt unchanged. Compare the normal Direct and Loop outputs with three changes, one at a time.

1. Feed the head another validation question from a different image. Match the question token count and use a fixed cyclic assignment within length when possible. Never supply an answer.
2. Replace the scalar patch gates by their mean within this image and question. Leave the signed patch directions unchanged.
3. Rotate the scalar gate map 180 degrees. This preserves the distribution of gate values and leaves the direction vectors at the original sites.

For every intervention report the change in mean per-question answer NLL against the intact arm. A positive change indicates that the intervention raised the loss. These checks probe dependence and are unable to distinguish all distribution-shift effects.

## Where do visual features change?

Use the union of entities annotated in the question and the short answer, with the same fractional patch coverage and exclusions as training. These annotations are read only to score maps after inference. Report the number of valid examples. The held-out test-dev questions have no role in this analysis.

Compare foreground and background means of the pre-update sigmoid gate, the relative size of the correction, and the relative change of the final merged visual tokens against the unmodified K=1 model. For the last measure, average the four target coverages in each native 2×2 group. Report changes in relative norm and cosine similarity. For a spatial check independent of the magnitude, compare each map with its 180-degree rotation. Display maps for the first valid validation questions in manifest order. Boxes and answers never enter the head.

A spatially selective gate is a learned predictor at the first pass. It cannot establish a benefit of running the second pass. The comparison of merged features probes where the effect arrives at the decoder. Localization of a change alone cannot establish that it improves the answer.

## Cost

Use one GPU and one question at a time, without sharing the initial pass between alternatives. Rotate measurement order, warm up each path, and synchronize around timing. Report the vision time for an image and question as well as the time for native greedy generation, including the vision branch. Count executed transformer blocks and estimate multiply-add cost from the actual grids. These are descriptive measurements for this hardware. The evaluation driver can cache work for multiple alternatives and questions and its pooled throughput is a different quantity.
