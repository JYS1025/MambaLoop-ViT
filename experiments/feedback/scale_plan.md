# Exploratory test of the second pass with a finer visual observation

The 2K development check showed a small, uncertain accuracy difference and nearly identical answer losses. A possible constraint on the second pass is the lack of new detail. This check separates the effect of a second observation from the contribution of learned spatial feedback. It is outside the main fixed-resolution trial. It was designed after the 2K results and before choosing the main checkpoint or scoring either reserved evaluation.

Use the same Direct head at the checkpoint chosen in the [main protocol](protocol.md). Keep the decoder, number of output tokens and question fixed. Obtain X at block 12 from the original image grid. In a second prefix call, resize the source RGB image to twice the height and width of that grid in pixels. Keep the same blocks 0–11. Average each aligned 2×2 group of fine features to one original patch and match its RMS to X at that location. Call the result Y. This uses more visual computation and sometimes simply upsamples the original image. Multi-scale pooling is motivated by [Scaling on Scales](https://arxiv.org/abs/2403.13043).

The first call to F, blocks 12–19, gives H = F(X). The Direct head uses X, H and the true question to obtain a spatial sigmoid gate G. Use that gate to mix the two input scales, then run the very same F on X + a G (Y − X). The final output always uses the usual Direct correction, tail and merger. There is one decoder call.

| Condition | Fine prefix | Calls to F | Weight on Y |
| --- | --- | ---: | --- |
| Direct | no | 1 | 0 |
| Fixed | yes | 1 | 0.4 a |
| Guided | yes | 2 | a G |
| Mean | yes | 2 | a mean(G) |
| Rotated | yes | 2 | a rotate180(G) |

The fixed value 0.4 approximates the early training gate means. Fixed can omit the first F. Mean and Rotated match the computation of Guided. Comparing Guided with Direct measures the full package. Comparing Guided with Fixed tests added feedback given the same two prefix resolutions. Comparing with Mean or Rotated tests the effect of where the correction is applied.

Check a = 0.5 and 1.0. Choose one common value for the variants using the lowest mean development answer NLL of Guided and Fixed. Break ties toward 0.5. Report both screening values, followed by exact match and NLL for all five conditions at the common setting. Proceed to the 8,000-question test-dev comparison only if Guided improves both development accuracy and NLL over Direct. Otherwise stop at development. Treat all analysis here as exploratory. This screen does not change the main method, selection or independent replication.
