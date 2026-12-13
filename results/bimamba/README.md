# Bi-Mamba candidate acceptance

[Method and inference](../../experiments/bimamba/README.md) · [Evaluation plan](../../experiments/bimamba/protocol.md) · [Same-image question checks](../../experiments/bimamba/probe_plan.md)

[![Candidate generation and patch acceptance](architecture.png)](architecture.pdf)

**Figure 3. Question-guided Bi-Mamba acceptance.** Loop and Direct use separate training runs. Each patch receives one scalar after the candidate has been computed. Patch 2 is highlighted to show how the two directions align.

[Vector PDF](architecture.pdf) · [Editable PowerPoint](architecture.pptx) · [Figure sources and checks](../../docs/figures/)

## Verified inputs and implementation

The [GPU preflight](preflight.json) used Qwen3.5-2B on a 20 GiB A100 partition with FP32 vision and a frozen NF4/BF16 decoder. The actual head sizes are 1,269,274 parameters for the bidirectional Mamba-2 model and 1,269,138 for the MLP. Both one-pass and repeated candidates reproduce the native output at initialization. Changing the second image in a batch left the first sequence unchanged. Both directional modules received gradients and updated during the single-example fit.

The largest absolute difference against an explicit sequential calculation was 4.77 × 10⁻⁷. The largest relative L2 gradient error, checked across the input and individual parameter tensors, was 1.89 × 10⁻⁶ or less. The [module hashes](official_modules.json) identify the 20 unmodified Python/Triton sources extracted from the [pinned release](official_wheel.json). See the setup guide for the Mamba-1 binary compatibility issue.

The [additional split](selection.json) covers 16,346 questions on 1,304 previously unused validation images. Each [input comparison](reserve_inputs.json) checks that full evaluation constructs the same prompt and pixels as the label-free API. Ground-truth answers enter scoring only. No GQA images, raw questions or reference strings are published here.

These checks address implementation correctness. Performance comparisons will be recorded separately after training and paired evaluation.
