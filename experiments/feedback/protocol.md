# Evaluation plan for question-conditioned visual feedback

This is a continuation experiment on the existing frozen 100K GQA PiSSA K=1 vision checkpoint. It addresses a different question from the original trial of ungated recurrence. Keep the native 384 pixel area limit, SDPA, FP32 vision, frozen NF4 language weights, BF16 language computation and effective batch of eight. Keep the 24 pretrained blocks, the merger and the initial adapter frozen.

## Comparisons fixed before continuation training

- **Base** runs the original K=1 checkpoint with no added module.
- **Direct** uses a trainable question-conditioned residual at the exit of blocks 12–19. Each block runs once.
- **Loop** uses the same module to feed information from the first output of blocks 12–19 back to their input. The eight blocks run again using the same objects and identical spatial metadata. All other blocks run once.

Let X denote the input to the window and H = F(X). The residual head receives both X and H plus frozen embeddings of the raw question. Its output R is a bounded signed vector for each patch. The final state for Direct is H + rms(H) R. For Loop it is F(X + rms(X) R). Root mean squares are per patch. R is initialized to zero. The trainable branches have matching parameter counts, initialization, data order, optimizer and schedule. They have different computation costs. Their difference measures using the correction before a second traversal versus adding it after one traversal. There is no claim to isolate depth from correction placement.

Train only the two separate residual heads. Use answer cross-entropy including the first terminator plus 0.05 times a balanced foreground/background sigmoid loss. Training boxes cover entities annotated in the question or short answer. Absent or unusable boxes contribute zero auxiliary loss. The forward computation receives neither target strings nor box coordinates. The causal language loss is teacher-forced. Generated answers use only image and prompt. This is a supervised extension inspired by [LoopLook](https://arxiv.org/html/2610.30824v1#S3.SS3), with a different recurrence and no learned halting or extra model inputs at inference.

## Data and outcomes

The training budget is up to 32K new GQA train questions drawn by hash from images in the previous train split. The 1K validation set is unchanged. Use 8K additional test-dev questions on the 386 test-dev images available locally, excluding the previous 2K question IDs and repeated image/question pairs. Images overlap within the same split only. The original test-dev subset was used historically. The new questions have not been used for scoring, training, or model selection.

Compare the heads at matching milestones of 2K, 8K, 16K, 24K and 32K. Use the common checkpoint minimizing the mean validation answer NLL of the two branches, breaking ties toward fewer training examples. Inspect generation on dev and record any subsequent design changes as exploratory. Do not select based on the held-out results. If resources restrict the number of milestones, disclose the available budget.

The primary endpoint is greedy exact match, with the existing prompt and scoring convention. Compare Loop against both Base and Direct on the same questions. The former measures the entire adaptation package. The latter tests its added recurrence under an equal trainable-parameter and data budget. Report answer NLL, net gains and losses, compute and paired 95% percentile intervals resampling images 5,000 times with seed 42. These are conditional on a single training seed. Compare the two main accuracy contrasts at 97.5% as well for a conservative family-wise check. Treat other contrasts and subgroups as exploratory. If a comparison fails to establish a benefit, report that outcome.
