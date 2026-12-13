# Can the learned location signal guide the acceptance gate?

This exploratory check was designed after the [development results](../../results/bimamba/) showed little patchwise variation. It uses those same 1,000 questions. The [reserve comparison](protocol.md) and [frozen readout](probe_plan.md) keep their original models and inputs. This check uses neither reserve examples nor reserve metrics.

## A single change at inference

Use the four fixed 24K heads. Each head already predicts a location logit $L_i$ from the question and the visual features of patch $i$. Keep the first state, candidate, proposal, and every weight fixed. For the original scalar gate $G_i$ and candidate difference $\Delta_i$, compute

$$
G'_i = \sigma\left(\operatorname{logit}(G_i)+L_i-b\right), \qquad
\sum_i \lVert\Delta_i\rVert_2^2 (G'_i)^2
= \sum_i \lVert\Delta_i\rVert_2^2 G_i^2.
$$

Calibrate $b$ independently for each image–question pair and head. The left side decreases with $b$. Use 32 bisections between the smallest and largest location logits in FP64 and cast the resulting gate to FP32. Keep the original gate for a constant prior or a zero update. Check the gate range and a relative error below $10^{-5}$ in squared update norm. This constraint applies at the shared window exit. The frozen tail and merger can still change downstream norms.

## Comparisons

Run all four heads with their own location predictions. Also run the original Bi-Mamba Loop and one control with only its location map rotated by 180 degrees. Recalculate the offset after rotation. Use no external boxes to compute gates. Replicate the original development scores before interpreting any differences.

* Measure exact match, answer NLL, within-image gate standard deviation and changes to greedy answers. Report paired whole-image bootstrap intervals using the original scoring functions.
* Load boxes **after** inference. For each valid coverage mask, report the fraction of squared update norm on the annotated area, using fractional patch coverage. Compare the aligned Bi-Mamba Loop to both its original and rotated versions.
* Only consider further study if the aligned Bi-Mamba Loop has more correct answers **and** lower mean NLL than its original, rotated, location-guided Bi-Mamba Direct and location-guided MLP Loop controls, and higher mean annotated-area fraction than the original and rotated versions. Otherwise stop here. No temperature search, retraining or follow-up on the reserve split. Passing this screen would still require independent validation.
