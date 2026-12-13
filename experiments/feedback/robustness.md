# Initialization sensitivity check

The main experiment selected 24,000 continuation questions using only the development set. On that set, guided hidden-state feedback answered 702 questions correctly and Direct answered 703. The small paired difference warrants a check of sensitivity to the initialization of the two new heads.

This additional comparison was fixed after the development result and before any reserved scoring. Use the same frozen 100K K=1 model and question order. Set the new head initialization seed to 43 instead of 42. Initialize both heads identically within the second run. Use exactly 24,000 training questions with the original 32,000-question learning-rate schedule. The 24K checkpoint is fixed for this run. Do not select it again or choose the better seed.

Report all three models for the original validation data, the 8,000 additional test-dev questions and the 8,000 previously unused validation images. Use the same prompts, scores and paired resampling. The original run stays primary. Both runs share the frozen SFT initialization, data order and evaluation questions. The second run tests head initialization only. Neither the per-seed intervals nor the difference between two runs estimates all training uncertainty. The spatial and multi-scale exploratory methods keep the original Direct head.
