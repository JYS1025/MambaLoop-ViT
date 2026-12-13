# Matched one-pass correction at the window input

This secondary control was added after the main validation results and before the reserved scores. In the main trial, Loop edits X and Direct edits H. Their difference includes both the information available to the subsequent window and the location of the correction. Is the first traversal helpful if both corrections go into the same window?

Hold the input to the correction fixed at X, the output of block 11. Let P be the output of block 3, eight blocks earlier. The first traversal in Loop produces H eight blocks later. In the additional one-pass control, called Entry, give the correction network X and P instead of X and H. The network, token order, gate bound, number of inputs, question embeddings, trainable parameters and auxiliary loss stay the same. Entry sends X + rms(X) R(X,P,q) through blocks 12–19 just once. Loop sends X + rms(X) R(X,H,q) through the same blocks a second time. Neither needs boxes at inference.

Use seed 42 and check that the head initializer, learning rates, data order and frozen model match the primary run. Stop at the fixed 24,000 continuation questions with the original 32,000-question schedule. Make no new selection. Report the main dev, the 8,000 additional test-dev questions and the 8,000 previously unused images. Compare Loop, Direct and Base with Entry on paired image samples using the same exact match and answer NLL. Do not replace Direct as the primary control or select which comparator to report.

This comparison holds the application point fixed. The extra computation makes deeper features available to Loop. It cannot establish how a one-pass model given different auxiliary features or additional capacity would perform. Entry uses only one head initialization and is exploratory.
