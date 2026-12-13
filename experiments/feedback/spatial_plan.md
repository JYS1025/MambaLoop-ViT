# Exploratory spatial resampling experiment

This extension is separate from the [main test](protocol.md). It uses the identical Direct head selected in the main test. Its training data, weights and development checkpoint are fixed by that protocol. No image, pixel or answer outside the evaluated input is seen by the proposed method.

## Motivation and design

Block outputs may have no useful new evidence to extract when reprocessed in the same form. Here the first 20 vision blocks and the Direct head select a second observation. A second call to those exact objects receives a redistribution of the **same preprocessed pixels**. It preserves all four boundaries, the order along each axis, the original patch grid and the number of language-model tokens. The final four blocks, merger and language model run once. This costs 44 block calls instead of 24 and changes the recurrent window and signal. The alternative is motivated by work on [spatial zoom and inverse feature maps](https://openaccess.thecvf.com/content/CVPR2023/papers/Thavamani_Learning_To_Zoom_and_Unzoom_CVPR_2023_paper.pdf) and [internal VQA localization](https://arxiv.org/abs/2506.21710).

The first gate is cubed. Its row and column marginals are smoothed with a three-tap triangular filter. For each axis, allocate fraction a according to the normalized marginal and fraction 1−a uniformly. Invert the piecewise linear cumulative distribution at the second view's pixel centers. Sample with bicubic interpolation, bound the result by the range of the original pixels and return to the native Qwen patch order. The second pass receives the true question.

Two output rules are evaluated. The “last” rule uses the corrected second output of block 19. The “mix” rule interpolates that representation back to the original patch centers using the forward cumulative map, then averages the original and aligned second outputs before block 20. Both outputs have the same Direct head correction as the one-pass reference.

## Decision rule written before development scoring

Compare a = 0.35 and 0.60 for each of the two rules, all on the full 1,000-question development split. Fix the checkpoint from the main experiment first. Use the lowest mean development answer NLL to choose the rule and strength, breaking ties by lower strength then “mix”. Show all four losses. Compare the best candidate to the unmodified Direct model and two controls run with the same second-pass procedure.

- **Other question** supplies a deterministic, preferably length-matched question from another image to the first head only. The final head and decoder always use the correct question.
- **Center** uses a fixed centered 2D Gaussian density with standard deviation 0.20 of each dimension. A static policy could omit the first pass.

Record development greedy exact match and NLL. Only carry this extension forward to the 8,000 reserved questions if the selected method lowers development NLL and improves development exact match over Direct. Freeze this decision before reading any reserved performance. The extension is exploratory even if it clears the screen. Count gains and losses on paired questions and bootstrap whole images. Do not attribute a change in a new view to hidden-state recurrence alone.
