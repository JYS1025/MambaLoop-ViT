# Question-conditioned feedback in a frozen Qwen3.5 vision window

This experiment starts at the existing 100K GQA K=1 PiSSA checkpoint. Its purpose is to test whether a second look at the same image can improve on a strong one-pass answer. The [evaluation plan](protocol.md) specifies the controls and held-out selection rule.

## Why change the recurrence?

The original K=3 GQA model learned to use its extra passes. With its weights fixed, the dev exact match was 63.9% at one pass and 67.1% at three passes. Independent K=1 SFT in that experiment reached 70.1%. Repeating blocks on their own output can force a model to spend its extra passes restoring a representation that was already useful. The GRU variant limited the size of that change, while the gate values varied little from patch to patch.

Here a first pass produces a summary that is used to edit the input to the second pass. The question is encoded from its own tokens only. The design uses the same 12–19 window and same 384-pixel area budget as the later PiSSA experiments. It is a separate method from the original Bi-Mamba proposal.

## Computation

For a single image, let $X$ be the input of block 12 and $H=F(X)$ the output of block 19. $F$ includes all eight blocks, with their fixed LoRA weights. The residual head takes the two patch states and a sequence of frozen question embeddings $Q$. A four-head attention operation uses patches as queries and words as keys and values. Each patch gets a scalar gate $g$ and a signed proposal $d$. For patch $i$,

$$
R_i = 0.2 \, \sigma(g_i)\, \tanh(d_i), \qquad
s(A_i)=\sqrt{\tfrac{1}{D}\sum_{j=1}^D A_{ij}^2}.
$$

| Path | State sent to blocks 20–23 | Vision block calls | Added trainable parameters |
| --- | --- | ---: | ---: |
| Base | $H$ | 24 | 0 |
| Direct | $H+s(H)R$ | 24 | 738,817 |
| Loop | $F(X+s(X)R)$ | 32 | 738,817 |

Each input correction has length at most 20% of the corresponding patch state. This is a bound **before** applying $F$. The nonlinear output can move farther. At initialization the direction projection is zero, so all three paths send exactly $H$ to the tail. Base can still be used with the trained heads bypassed. The two feedback heads are initialized identically and updated independently.

Direct and Loop each use answer-token cross-entropy and a balanced patch localization loss with weight 0.05. The foreground target covers annotated entities mentioned in the question or short answer. Fractional coverage is computed in image coordinates, then reordered into the native 2×2 merge layout. Questions without usable boxes use the answer loss alone. The image and question are the only inputs during generation.

Training shares the identical frozen prefix and first pass across the two conditions. Autograd tracks both trainable heads and the downstream computations through the frozen repeated window, tail, merger and decoder. Precision stays FP32 in the vision branch and NF4/BF16 in the language branch. No TF32 is enabled.

## Reproduction

Start with the [project environment](../../README.md#reproduce-training), the local 100K GQA manifests and annotations, the 100K K=1 PiSSA checkpoint, and its PiSSA initialization cache. The small head checkpoints alone cannot reconstruct the base. The example configuration pins these local inputs by SHA-256. For independent replications, point a separate configuration at the new base checkpoint and its checksum, verify the resulting selection manifest and update its checksum as needed. Use new directories for each experiment.

```bash
export PYTHONPATH="$PWD:$PWD/src"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TOKENIZERS_PARALLELISM=false
python -m experiments.feedback.prepare
python -m experiments.feedback.input_audit
python -m experiments.feedback.prompt_audit dev --output artifacts/feedback/inference_inputs.json
python -m experiments.feedback.prompt_audit final --output artifacts/feedback/final_inputs.json
python -m experiments.feedback.preflight
python -m experiments.feedback.benchmark
lengths="166 165 167 169 168 170 162 171 163 164 161 172 173 174 175 176 180 179 177 181 160"
python -m experiments.feedback.train --until 400 --replay $lengths
python -m experiments.feedback.train --resume --until 2000 --replay $lengths
python -m experiments.feedback.evaluate --steps 2000 --output artifacts/feedback/dev2k
python -m experiments.feedback.train --resume --replay $lengths
python -m experiments.feedback.evaluate --output artifacts/feedback/dev
python -m experiments.feedback.diagnose
python -m experiments.feedback.profile
python -m experiments.feedback.view_study --output artifacts/feedback/views_dev
python -m experiments.feedback.scale_study --output artifacts/feedback/scales_dev
python -m experiments.feedback.evaluate --role final \
  --selection artifacts/feedback/dev/summary.json --output artifacts/feedback/heldout
```

Preparation reads only the original GQA source files and images and writes separate manifests. It downloads the [Stanford GQA scene graph archive](https://cs.stanford.edu/people/dorarad/gqa/download.html) if the supplied `--archive` is missing. Only train scene graphs are read. The held-out manifest comprises 8,000 additional balanced test-dev questions on the locally available test-dev images. Their IDs and normalized image/question pairs exclude the previously used 2,000. Images are shared within this test split. The train, validation and test splits have disjoint image IDs, byte hashes and question IDs.

The training CLI resumes at a completed optimizer step without restarting the learning-rate schedule. The head pairs saved at milestones share a single sample cursor. `--replay` allows verified, exact, unpadded decoder sequence lengths to run via CUDA graphs. Other shapes follow the eager path. Replay checks gradients and losses against the native decoder. A first eager decoder backward warms the persistent NF4 cache. Each captured shape has its own CUDA graph pool. The decoder rematerializes layer activations during backward. The admission check considers both PyTorch reservation and free device memory. The number of captured shapes can therefore vary across devices and launches. These choices preserve the order of questions. Omit `--replay` for the regular path.

The benchmark checks individual steps against ordinary execution. To audit an entire training trace, stop two runs at a common boundary and run `python -m experiments.feedback.compare_training reference_run candidate_run --output comparison.json`. It checks the head parameters, optimizer state, next-sample position, random number states, training conditions and numerical logs through the saved step. Only execution-time measurements, memory readings and the implementation hash of the decoder replay module may differ.

The evaluation CLI first scores the available paired heads on dev. The checkpoint with the best average answer NLL across Direct and Loop is used for both. The held-out invocation checks the validation selection and checkpoint digest. The default evaluator reuses frozen image states and captures fixed-length decoder work, with direct comparisons against Transformers. Use `--plain` to run native generation throughout. The saved answer CSV contains numerical results without image bytes or raw answer strings.

[Mechanism tests](diagnostics.md) use the selected heads on development examples. They check the question, spatial gate distribution, visual changes before and after the BF16 interface, and the location of the change at the merger. Ground-truth masks are loaded after the forward passes. The profile measures synchronized timings per question with a fresh image encoding in each arm, including a separate normal greedy generation measurement.

The [exploratory resampling experiment](spatial_plan.md) reuses exactly the Direct head to steer a second look at the same pixels. It has a separate decision rule. Only if both criteria pass, run `python -m experiments.feedback.view_study --role final --output artifacts/feedback/views_heldout`. The [two-scale study](scale_plan.md) checks whether a finer visual prefix changes the effect of a repeated window. Fixed and Guided both consume the same two input scales. It uses its own development screen. Only when it passes, run `python -m experiments.feedback.scale_study --role final --output artifacts/feedback/scales_heldout`. Both screens take place before examining reserved results. The main comparison always runs.

After the development diagnostics, an [exit gate intervention](exit_plan.md) checked whether the spatial concentration of an update could be restored at the end of the repeated window. Run `python -m experiments.feedback.exit_study --output artifacts/feedback/exit_dev` after diagnosis and before any reserved evaluation. Only run `python -m experiments.feedback.exit_study --role final --output artifacts/feedback/exit_heldout` after the main reserved evaluation and if the development file has `qualifies` set to true.

## Additional check on separate images

The [image-level replication](replication.md) uses one question per previously unused GQA validation image. This adds about 1.1 GiB of image data. The range downloader reuses the source provenance recorded by the original project. It verifies image CRCs and SHA-256 separation against previous examples. Record the manifest digest before scoring.

```bash
python -m experiments.feedback.replication --target artifacts/feedback/extra_images
python -m experiments.feedback.prompt_audit independent --data artifacts/feedback/extra_images \
  --output artifacts/feedback/independent_inputs.json
python -m experiments.feedback.evaluate --role independent --independent-data artifacts/feedback/extra_images \
  --independent-sha256 a599adb5ca2cbe9f287e1c75371ad3288bb0b01302a6ffca32affe1415d928af \
  --selection artifacts/feedback/dev/summary.json --output artifacts/feedback/independent
```

The example digest is specific to this selection. Change the image location with `replication --target` and the corresponding evaluation option `--independent-data`. The additional set is evaluated with exactly the same checkpoint and paired scoring as test-dev. Report the two datasets separately.

## Sensitivity to head initialization

The [repeat](robustness.md) changes only the head seed. Both runs start from the same trained K=1 vision checkpoint and use the same continuation data order. Stop this repeat at the primary selection of 24,000 questions while retaining the original 32,000-question learning-rate schedule. Reuse the exact decoder lengths listed above. Both seeds must be reported.

```bash
c=experiments/feedback/seed43.json
r=artifacts/feedback/seed43
python -m experiments.feedback.train --config "$c" --output "$r/run" --until 24000 --replay $lengths
python -m experiments.feedback.evaluate --config "$c" --run "$r/run" --output "$r/dev"
python -m experiments.feedback.evaluate --config "$c" --run "$r/run" --role final \
  --selection "$r/dev/summary.json" --output "$r/heldout"
python -m experiments.feedback.evaluate --config "$c" --run "$r/run" --role independent \
  --independent-data artifacts/feedback/extra_images \
  --independent-sha256 a599adb5ca2cbe9f287e1c75371ad3288bb0b01302a6ffca32affe1415d928af \
  --selection "$r/dev/summary.json" --output "$r/independent"
```

The [released numerical results](../../results/feedback/README.md) include per-question indicators, losses and training traces. From the repository root, run `python -m experiments.feedback.verify --primary-only` with NumPy. It checks the summaries, selections, paired intervals, baseline rows, telemetry and optimizer traces. Regenerating predictions requires the data and CUDA runtime described above.

The post hoc question breakdown is optional. After both pairs have been evaluated, `python -m experiments.feedback.breakdown --independent-data artifacts/feedback/extra_images` exports semantic and structural group indicators along with per-seed and two-seed descriptive differences. The combined intervals resample images with both runs inside a draw. No groups enter training or selection.

## One-pass control with the same correction position

The [Entry control](entry_plan.md) uses the outputs of blocks 11 and 3. Both features are available before reaching block 12. It edits the input to blocks 12–19 using the same architecture and initialization as Loop. It traverses all blocks exactly once. Train the head on the same first 24K questions under the full schedule. Its evaluation reads the three primary summaries to enforce the fixed examples and checkpoint.

```bash
python -m experiments.feedback.entry --replay $lengths
python -m experiments.feedback.entry_eval --independent-data artifacts/feedback/extra_images
```

## Measuring the encoder output

The [spatial readout](readout_plan.md) uses the five frozen encoders after both runs have finished. A separate linear regression for each one predicts coverage from its merged FP32 tokens. Only training images after the 24K stop and outside the selected heads' image set can fit a probe. The additional images supply a single evaluation per eligible image. No readout is used to answer questions.

```bash
python -m experiments.feedback.readout --independent-data artifacts/feedback/extra_images \
  --independent-sha256 a599adb5ca2cbe9f287e1c75371ad3288bb0b01302a6ffca32affe1415d928af
```

## Inference without annotations

With the base, selected head checkpoint and development summary available, run the following from the project root.

```bash
python -m experiments.feedback.predict path/to/image.jpg "What is on the table?" --arm all
```

Use `--arm base` to run the frozen one-pass reference without a new head. For a single image, [inference.py](inference.py) supplies a scoped context that installs the selected head for one call to `generate`, then restores the original tower. Restrict this experiment to one image and one question at a time. Model mutation during a call precludes concurrent use of the same instance.

## Run tests

```bash
python -m pytest -q tests/test_feedback.py tests/test_spatial_feedback.py
```

The tensor tests include exact zero-correction equivalence, block identity, question-only inputs, restoration after exceptions, foreground weights, native patch permutations, image sampling coordinates, learning rates, gradient propagation and validation selection. GPU checks use the actual frozen Qwen checkpoint.

## Interpretation

A comparison of Loop with Base measures the full package, including extra questions, grounding labels and parameters. Direct controls for these additions. Its difference from Loop still includes correction placement and inference cost. A separate experiment would be needed to isolate those two factors. The image-level intervals condition on a fixed trained model. The second initialization probes one source of training variation.

## Portable weights

Use a [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) installation with the revision in the repository lockfile and the same runtime versions as the source project. The following commands export only the vision adapters, the matching initialization factors and the two selected heads as FP32 SafeTensors. They compare the original runtime and a fresh loading of the bundle on 16 validation prompts, including all three model paths.

```bash
python -m experiments.feedback.portable
python -m experiments.feedback.verify_portable
python -m experiments.feedback.verify_portable --bundle artifacts/feedback/adapters
```

A recipient with the extracted adapter directory and the pinned model can run the following without any of the GQA data, training traces or original training checkpoints.

```bash
python -m experiments.feedback.predict image.jpg "What is on the table?" \
  --bundle adapters --model-path artifacts/checkpoints/Qwen3.5-2B --arm all
```

The bundle does not fuse the LoRA weights into the base. The loader reconstructs the original PiSSA residual first, preserving its FP32 operation order. It creates a short-lived cache file from verified tensors for the existing project adapter interface. The model folder needs the revision metadata produced by the project setup. The decoder remains in NF4/BF16 and the inference code expects a single CUDA device.

The larger bundle adds Entry and both second-initialization heads to the same primary weights. Export it after completing the three training jobs and validation runs.

```bash
python -m experiments.feedback.controls
python -m experiments.feedback.verify_portable --suite
python -m experiments.feedback.verify_portable --suite --bundle artifacts/feedback/suite
python -m experiments.feedback.predict image.jpg "What is on the table?" \
  --bundle artifacts/feedback/suite --arm suite
```

The inference choices `entry`, `direct43` and `loop43` use the supplementary file. The original `all` option keeps the three primary paths. Each arm uses one question and one image. Calling all six sequentially is for inspection.

## Development-only mechanism test

After reviewing the two localization measurements, we specified a [within-window intervention](transport_plan.md). Run `python -m experiments.feedback.transport` after both 24K Loop heads have been evaluated on development. The script compares the usual second pass against holding the original attention contribution, the original feed-forward contribution or both. This leaves residual additions intact. In a separate check the correction is limited to a quarter of the patches, so any response at other patches before the merger directly reveals spatial interaction. Neither control selects weights for reserved evaluations.

## Follow-up

[The candidate-gate study](../bimamba/README.md) separates the auxiliary patch classifier from the final update decision. A bidirectional Mamba-2 gate can observe the actual proposed change, with a parameter-matched MLP and a one-pass control. It uses the fixed 24K continuation prefix and a further image-disjoint validation subset. Its results remain separate from this experiment.

## Rebuild the figures and report

The renderers read the published tables and run on CPU. They use NumPy, ReportLab, FontTools, DejaVu Sans and Poppler's `pdftoppm`. Set `FONT_DIR` to the directory containing `NanumGothic-Regular.ttf` and `NanumGothic-Bold.ttf` for Korean text.

```bash
python scripts/feedback/plots.py
python scripts/feedback/report.py --pages 123567 --path preview.pdf
```

Omit both options on the second command for the full PDF after the Entry and portable checks. The [release script](../../scripts/feedback/release.py) collects the numerical outputs of this specific experiment. It checks the original plans and rejects changes to published tables.
