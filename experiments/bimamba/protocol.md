# A spatial gate trained to accept or reject a candidate

This is a separate follow-up, designed after the first feedback study's seed-42 assessments. No comparison below will use those images to select or evaluate this new method. The first study's conclusions stand regardless of these results. The initial experiments revealed selective patch gates and little answer improvement. Applying the spatial gate again after training increased spatial contrast without improving accuracy. The new gate explicitly sees the candidate before making a decision and learns that decision through the answer loss.

## Model

Use the same frozen 100K PiSSA K=1 Qwen3.5-2B, blocks 12–19 inclusive as F, BF16 computation on NF4 decoder weights, 384-pixel area limit, and FP32 vision without TF32. Keep one decoder invocation per answer. X is the original window input. H is F(X). Use exactly the original shared blocks with their original positional metadata.

1. Build patch representation P from X, H and question embeddings as in the first feedback study. Use the same balanced auxiliary supervision on a scalar readout of P. This readout has no direct control of the acceptance gate.
2. Propose a patch correction D = 0.2 tanh(direction(P)). The direction projection starts at zero. Let s denote RMS over a patch's hidden channels.
3. For Direct, set C = H + s(H) D. For Loop, set C = F(X + s(X) D). Both are H at initialization. A bypass yields the original K=1 regardless of head weights.
4. The acceptance gate reads the actual candidate change with Z = LN(W [H/s(H) ; (C−H)/s(H)] + P). The division is protected at zero. Restore raster order. Use independent forward and backward official Mamba-2 blocks, fuse their outputs with a linear projection and normalization, then apply a scalar sigmoid readout per token. Restore the native Qwen 2×2 layout. Reset for each image. Width 128, state 64, convolution 4, expansion 2 and head dimension 64. Initialize output weights to zero, bias −2. The MLP control replaces each directional block with an independent two-layer token-wise projection of hidden width 456 and GELU.
5. Send H + G ⊙ (C − H) to the original tail and merger. Only the new modules train. The bidirectional scan is used for acceptance, with no scan of earlier iterations. This design tests a modified version of the original proposal. It retains an input anchor, adds a question and avoids feeding H directly back as the input of F.

## Fixed comparisons and data

For each gate type, train Direct and Loop independently with identical initialization within type. Retain seed 42 and the same starting states for parameters common to both gate types. Each head sees the same first 24,000 continuation questions, same order, batch size eight, AdamW, same 32K learning-rate schedule, same 0.05 location loss and no new stopping choice. Check for nonzero gradients and an update in both directions after the initially zero projections begin learning. Report actual parameter counts. Do not select a better development checkpoint or a favorable seed.

Use the established 1K selection set for diagnostics. For the new assessment take **all remaining** balanced GQA validation images and questions after excluding train, project validation and test-dev manifests, all pilot data, the continuation manifests and the 8,000-image check. Exclude repeated image IDs, byte digests and question IDs across splits. Within the new split keep one record per identical image and whitespace- and case-normalized question, breaking ties by question ID. Use no answers, difficulty scores or model predictions for selection. Keep question weights equal. This is a disjoint subset of the official validation data, not an official benchmark score.

Primary contrasts on greedy exact match are Bi-Mamba Loop minus Bi-Mamba Direct and Bi-Mamba Loop minus matched MLP Loop. Report answer NLL and paired image bootstrap intervals at 95% and 97.5% for both, using the earlier scoring and 5,000 resamples. Include MLP Direct, the frozen K=1 and the original fixed seed-42 Direct and Loop as references. Compare the loop differences between the two gate types descriptively. Do not combine these questions with any earlier test. Account for additional vision computation. The results are conditional on this one seed.

## Mechanism

On the development set only, hold the trained Bi-Mamba Loop candidate fixed and compare its normal gate with a spatial mean, a fixed shuffled scan with correct inverse permutation, and full acceptance. The same shuffle on MLP must preserve its decisions up to floating-point tolerance. Record gate distributions and paired changes in answer loss. These checks do not change model selection. Spatial selectivity and better language scores are separate hypotheses. This K=2 experiment does not test stability for larger loop counts.
