# Why an extra pass changed so few net answers

The [two planned comparisons](../README.md#assessment-on-previously-unused-images) use a fresh GQA validation subset. The analyses here are **exploratory**. They use saved predictions, training logs, gate summaries and frozen tensors. They do not change model outputs or select another checkpoint.

## The acceptance scalar behaved like a common multiplier

Bi-Mamba Loop accepted 42.64% of the proposed change on average. Its mean within-question standard deviation across patches was 0.000386 on a 0–1 scale. The means of individual questions ranged from 0.42562 to 0.42670. There was a real update. Its average size was 5.169% of the first-pass patch norm. Each patch still had its own candidate vector.

| Trained head | Readout ceiling | Observed mean | Mean patch SD | Mean sigmoid slope |
|---|---:|---:|---:|---:|
| Bi-Mamba Loop | 0.42793 | 0.42640 | 0.000386 | 0.24458 |
| Bi-Mamba Direct | 0.69129 | 0.68955 | 0.000486 | 0.21407 |
| MLP Loop | 0.71338 | 0.71328 | 0.000034 | 0.20451 |
| MLP Direct | 0.72228 | 0.02735 | 0.105111 | 0.01521 |

The ceiling is an upper bound for the **learned final weights**. It moves as training changes those weights. The [step-150 checkpoint](readout_prefix.csv) had a Bi-Mamba Loop ceiling of 0.17730 and a mean of 0.16745 on the next training batch. The [final checkpoint](readout_bounds.csv) has a higher ceiling. These snapshots use different examples.

### How the bound follows from the saved weights

The [acceptance module](../../../experiments/bimamba/model.py) applies LayerNorm after the fusion projection, then a scalar linear transformation and sigmoid. For a patch, write $x$ for the vector entering that last LayerNorm, $d=128$, $P=I-\mathbf{1}\mathbf{1}^{\top}/d$ and $s=\sqrt{\|Px\|^2/d+\epsilon}$. Define $h=Px/(\sqrt d\,s)$. Then $\|h\|\leq1$ and $Ph=h$.

Let $\gamma,\beta$ be the normalization scale and shift, and $w,b$ the scalar readout. The logit obeys

$$
\ell=a+R\,r^\top h,\qquad
a=b+w^\top\beta,\qquad
v=P(w\odot\gamma),\qquad
R=\sqrt d\,\|v\|,\qquad r=v/\|v\|.
$$

For nonzero $v$ this gives $\sigma(a-R)\leq G\leq\sigma(a+R)$. At zero $v$, the gate is simply $\sigma(a)$. For Bi-Mamba Loop the learned bias is −1.98045, the LayerNorm shift adds 0.02037, and $R=1.66978$. The largest possible logit is −0.29030. Its sigmoid is **0.42793**. A new image cannot make that trained head accept the entire candidate through its normal readout.

The mean sigmoid slope is close to its theoretical maximum of 0.25. The nearly constant response arises earlier. The normalized features project very close to the maximum along the readout direction. This conclusion concerns the final gate features, leaving the input tokens, candidate and other internal representations free to vary.

### How close is the alignment?

Use equal question weights and uniform patch weights within each question. For per-question gate mean $m_i$ and population SD $s_i$, let $\mu=E[m_i]$ and $V=\operatorname{Var}(m_i)+E[s_i^2]$. Then the mean sigmoid derivative is $\mu(1-\mu)-V$. The [assessment summaries](reserve_gates.csv) separate variation between images, between questions on one image, and within each patch sequence. [Development summaries](dev_gates.csv) use the same convention. Image means in that variance decomposition are weighted by their number of questions.

The [recorded fractions](../reserve/answers.csv) below 0.1 and above 0.9 are zero for both Bi-Mamba heads and MLP Loop. On this interval the absolute second derivative of logit is at most 98.766. Taylor's theorem gives

$$
\left|E[r^\top h]-\frac{\operatorname{logit}(\mu)-a}{R}\right|
\leq \frac{49.383\,V}{R}.
$$

For Bi-Mamba Loop, $\sqrt V=0.000418$ and the transformation error is below 0.000006. The [mean projection bound](alignment_bounds.csv) is approximately **0.99625** on a scale from −1 to 1. For the first four [development maps](../dev/maps.json), the same projection computed individually on all 2,032 saved patches averages 0.99588. MLP Direct has substantial mass below 0.1, so we do not apply this approximation to it.

The local derivative also explains why the alignment matters. Write $\rho=r^\top h$. For the fusion input $x$ to the final LayerNorm,

$$
\frac{s^2\|\nabla_x\ell\|^2}{\|v\|^2}
=\|r-\rho h\|^2 \leq 1-\rho^2.
$$

The root mean square of this **scaled** derivative is bounded by $\sqrt{1-E[\rho]^2}$, about 0.087 for Bi-Mamba Loop. The bound concerns the local readout at fixed weights. It does not bound the entire network gradient or establish why training reached this configuration. The calculations use the real-valued formula and recorded floating-point summaries.

### Do the outputs depend on local gate variation?

The [development interventions](../dev/summary.json) keep the candidate fixed. Replacing the learned gate with the mean for that image and question changed eight decoded answers out of 1,000. Shuffling the scan and undoing the permutation changed nine. All merged BF16 inputs changed in both tests. Forcing full acceptance changed 34 answers. The first two interventions test spatial dependence. The third also changes the scale.

The [training summaries](optimization.csv) use pre-clipping gradient norms. The median ratio of the combined two scan gradient norms to the full head norm was 0.00268 for Bi-Mamba Loop. The corresponding readout ratio was 0.23327. Both scans received gradients from update 3. These ratios depend on parameterization and cannot be read as shares of the learning progress.

In the current formulation the answer loss sees the product of the gate and candidate difference. Its derivative with respect to a gate logit at a patch is $G(1-G)\langle \nabla_{H'}L,C-H\rangle$. The auxiliary location loss supervises a **different** output. A question-dependent proposal can carry local variation while a scalar adjusts global strength. The training objective permits this solution. The observed alignment and interventions support it. They do not isolate which part of the optimization led to it.

## Gains and losses nearly canceled

Bi-Mamba Loop and Direct differed in correctness on 333 of 16,346 questions. Base also missed 80 of Loop's 166 gains over Direct. Conversely, Direct fixed 93 Base mistakes that Loop missed. The other 86 gains and 74 losses occurred on questions Base got right. The two contributions to Loop minus Direct are −13 and +12, or **−1 overall**. These comparisons use separately fitted heads. Unlike the [historical depth intervention](../../feedback/history/diagnosis/), the Direct model is a separate control.

| GQA subset | Questions | Loop gains / losses vs Direct | Net | Difference in points |
|---|---:|---:|---:|---:|
| Open relation queries | 4,964 | 68 / 48 | +20 | +0.403 |
| All other questions | 11,382 | 98 / 119 | −21 | −0.185 |

The [question groups](reserve_types.csv) come from the [GQA types](reserve_topics.csv). The first group requires structural type `query` and semantic type `rel`. The remaining types are split by the same two flags in the CSV. The `rest` row aggregates the other three groups. The paired [difference between groups](reserve_interaction.csv) is +0.587 points with a 95% interval of [+0.054, +1.130] and a 97.5% interval of [−0.025, +1.194]. MLP also exhibits cancellation on this subset, with +25 and −22 answers. The earlier question-guided heads on [two other evaluation sets](past_interaction.csv) showed no consistent subgroup pattern across seeds. The current subgroup pattern needs independent confirmation.

## Why NLL and accuracy give different impressions

For each row below, subtract the reference NLL from Bi-Mamba Loop NLL. Sum each outcome group's changes and divide by **all 16,346 questions**. The three contributions add to the overall difference up to rounding.

| Reference | Both wrong | Both correct | Correctness differed | Overall |
|---|---:|---:|---:|---:|
| Frozen K=1 | −0.002695 | +0.000804 | −0.000172 | −0.002062 |
| Bi-Mamba Direct | +0.004486 | −0.004221 | −0.000211 | +0.000055 |
| MLP Loop | +0.001152 | −0.001105 | −0.000201 | −0.000155 |

Against Base, the gain in reference-answer likelihood was concentrated in 4,809 questions that both systems missed. The equivalent Direct model also reduced total NLL relative to Base, by 0.002117. [Loss components](reserve_nll.csv) and [answer transitions](reserve_transitions.csv) group questions by observed correctness and describe the outcomes. They cannot identify a treatment effect for a population chosen before prediction.

## Did localization track the answers?

Join the [location scores](../probe/ranking.csv) to [the greedy outcomes](../reserve/answers.csv) by question ID and verify image equality. Of 333 questions with different correctness for Bi-Mamba Loop and Direct, 311 have eligible masks. The comparison below uses one weight per question so each correction counts once. The planned location result averages images equally.

| Bi-Mamba Loop relative to Direct | Questions | Higher AUC | Equal | Lower AUC | Mean AUC difference |
|---|---:|---:|---:|---:|---:|
| Corrected a Direct error | 153 | 48 | 1 | 104 | −0.01596 |
| Lost a Direct answer | 158 | 56 | 0 | 102 | −0.01547 |

The [matched AUC difference](probe_answers.csv) was similar for these two outcomes. Subtracting the loss group's mean from the gain group's mean gives [−0.00049 with a 95% interval of −0.01022 to +0.00897](probe_separation.csv). Using the matched-minus-alternate question effect gives +0.00742 [−0.00113, +0.01578]. Both comparisons condition on the model outcomes. They show why an average location score alone cannot identify which VQA errors the repeated path fixes.

## Weighting and uncertainty

The planned unit is the question. Each image contributes between 1 and 71 questions. With [equal image weights](reserve_sensitivity.csv), the Loop versus Direct difference is +0.025 points [−0.293, +0.365]. Bi-Mamba Loop versus MLP Loop becomes +0.311 [+0.025, +0.624]. Its 97.5% interval [−0.019, +0.671] includes zero. On images with at most the median of ten questions, the latter comparison has 18 net gains across 3,635 questions. All other images have 13 net losses across 12,711 questions. This sensitivity check does not change the planned question-weighted result.

Resample whole images together across models, including for subgroup differences. The percentile intervals use 5,000 draws, NumPy's default random generator and seed 42. The diagnostic comparisons are unadjusted for multiple exploration and use one trained seed for the new heads.
