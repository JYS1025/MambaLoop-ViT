# Bi-Mamba candidate acceptance

[Method and inference](../../experiments/bimamba/README.md) · [Evaluation plan](../../experiments/bimamba/protocol.md) · [Same-image question checks](../../experiments/bimamba/probe_plan.md)

[![Candidate generation and patch acceptance](architecture.png)](architecture.pdf)

**Figure 3. Question-guided Bi-Mamba acceptance.** Loop and Direct use separate training runs. Each patch receives one scalar after the candidate has been computed. Patch 2 is highlighted to show how the two directions align.

[Vector PDF](architecture.pdf) · [Editable PowerPoint](architecture.pptx) · [Figure sources and checks](../../docs/figures/)

## Verified inputs and implementation

The [GPU preflight](preflight.json) used Qwen3.5-2B on a 20 GiB A100 partition with FP32 vision and a frozen NF4/BF16 decoder. The actual head sizes are 1,269,274 parameters for the bidirectional Mamba-2 model and 1,269,138 for the MLP. Both one-pass and repeated candidates reproduce the native output at initialization. Changing the second image in a batch left the first sequence unchanged. Both directional modules received gradients and updated during the single-example fit.

The largest absolute difference against an explicit sequential calculation was 4.77 × 10⁻⁷. The largest relative L2 gradient error, checked across the input and individual parameter tensors, was 1.89 × 10⁻⁶ or less. The [module hashes](official_modules.json) identify the 20 unmodified Python/Triton sources extracted from the [pinned release](official_wheel.json). See the setup guide for the Mamba-1 binary compatibility issue.

The [additional split](selection.json) covers 16,346 questions on 1,304 previously unused validation images. Each [input comparison](reserve_inputs.json) checks that full evaluation constructs the same prompt and pixels as the label-free API. Ground-truth answers enter scoring only. No GQA images, raw questions or reference strings are published here.

## Training behavior

All four heads saw the same 24,000 questions in the same order, at eight questions per optimizer update. The frozen starting point was the 100K K=1 PiSSA checkpoint. Each run stopped after 3,000 updates on the common 32K learning rate schedule. The two mixers differ by 136 parameters. All other initial head tensors match. Both mixer branches had nonzero gradients from step 3 through step 3,000 in all four heads.

[![Training losses, paired differences, mean gate and accepted changes for the four heads](training.png)](training.pdf)

The first numeric column averages training NLL over the full trajectory. The other columns average questions 22,401–24,000 of that trajectory. Gate SD measures variation **between patches in the same image** for a given question. Change magnitudes compare each patch’s candidate or accepted change with the norm of its first-pass state before averaging. These are training measurements taken as the weights evolved.

| Gate and path | Training NLL | Gate mean | Gate SD | Candidate change | Accepted change |
|---|---:|---:|---:|---:|---:|
| MLP Direct | 0.451604 | 0.0271 | 0.10327 | 7.60% | 0.26% |
| MLP Loop | 0.451192 | 0.6971 | 0.00004 | 14.55% | 10.14% |
| Bi-Mamba Direct | 0.451071 | 0.6810 | 0.00051 | 8.16% | 5.56% |
| Bi-Mamba Loop | 0.452073 | 0.3916 | 0.00115 | 12.11% | 4.74% |

Both Loop heads applied appreciable updates despite little patch-to-patch variation in the acceptance scalar. A nearly uniform gate can still yield spatially varying updates because each patch has a different candidate. Training loss alone cannot establish an advantage on unseen images.

The [MLP pair](mlp/updates.jsonl) used 3.30 hours of logged updates with a PyTorch peak reservation of 10.94 GiB. The [Bi-Mamba pair](bimamba/updates.jsonl) used 3.66 hours and 10.80 GiB. Each duration covers both heads together. Peak reservation excludes allocations outside PyTorch.

### Interrupted training and verification

The first Bi-Mamba process received SIGTERM after update 164. The last saved checkpoint was step 150, or 1,200 questions. The restart kept the first 150 log records byte for byte. All 14 re-executed updates reproduced every logged numerical field except time and memory. They count only once. The first process did not write its final decoder counters.

We independently ran the first 1,200 questions again from initialization. All 150 numerical update records, head tensors, optimizer states and RNG states matched the saved checkpoint and original trajectory exactly. [The first session record](bimamba/session_000000_001200.json) explicitly identifies that independent run as the source of the prefix memory and decoder counters. [The second session](bimamba/session_001200_024000.json) covers the actual resumed run. Reported training time uses the original trace and excludes the duplicate work. The [offline verifier](../../experiments/bimamba/verify.py) checks both comparison digests against the released log.
