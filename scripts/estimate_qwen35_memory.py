#!/usr/bin/env python3
"""Calculate a transparent planning budget; this is not a CUDA profiler.

Inputs contain public checkpoint tensor counts and an nvidia-smi snapshot.
All activation coefficients are explicit engineering assumptions, not measured
tensor lifetimes or a mathematical upper bound on PyTorch peak allocation.
"""

import argparse
import json
from pathlib import Path

GIB = 2**30
MIB = 2**20


def gate_parameters(hidden_size, width=128, state=64, conv=4, expand=2, head=64):
    inner = width * expand
    assert inner % head == 0
    heads = inner // head
    groups = 1
    conv_channels = inner + 2 * groups * state
    directional = {
        "input_projection": width * (2 * inner + 2 * groups * state + heads),
        "depthwise_convolution_and_bias": conv_channels * (conv + 1),
        "dt_bias_A_log_D": 3 * heads,
        "gated_rmsnorm": inner,
        "output_projection": inner * width,
    }
    external = {
        "input_projection_bias_free": 2 * hidden_size * width,
        "affine_layernorm": 2 * width,
        "bidirectional_fusion_bias_free": 2 * width**2,
        "scalar_output_and_bias": width + 1,
    }
    total = 2 * sum(directional.values()) + sum(external.values())
    return {
        "one_mamba2_direction": directional,
        "one_direction_total": sum(directional.values()),
        "external": external,
        "total": total,
        "fp32_weights_gradients_adam_bytes": total * (4 + 4 + 8),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("reports/qwen35_2b_memory_inputs.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/qwen35_2b_memory_estimate.json"))
    args = parser.parse_args()
    inputs = json.loads(args.inputs.read_text())
    config = inputs["config"]
    vision, text = config["vision_config"], config["text_config"]
    groups = inputs["checkpoint_groups"]
    checkpoint_bytes = sum(group["bytes"] for group in groups.values())
    regular_bytes = checkpoint_bytes - groups.get("mtp", {}).get("bytes", 0)
    regular_parameters = sum(group["parameters"] for key, group in groups.items() if key != "mtp")
    gate = gate_parameters(vision["hidden_size"])
    frozen_gib = checkpoint_bytes / GIB  # Conservatively includes unused MTP weights.
    gate_state_gib = gate["fp32_weights_gradients_adam_bytes"] / GIB
    free_gib = inputs["gpu"]["free_mib"] / 1024

    assumptions = {
        "batch_size": 1,
        "frozen_backbone_precision_bytes": 2,
        "gate_parameters_and_gradients": "FP32; BF16 autocast for supported operations",
        "gate_optimizer": "FP32 Adam first and second moments; no duplicate FP32 master needed",
        "selected_blocks_half_open": [12, 16],
        "nonimage_tokens_default": 256,
        "training_cache": False,
        "attention_backend": "memory-efficient SDPA/Flash Attention; no retained dense attention matrices",
        "decoder": "training-capable efficient Gated DeltaNet path; PyTorch fallback not bounded here",
        "checkpointing": False,
        "text_vector_buffer_slots_per_layer": 32,
        "text_mlp_buffer_slots_per_layer": 4,
        "vision_vector_buffer_slots_per_active_layer": 16,
        "vision_mlp_buffer_slots_per_active_layer": 4,
        "loss_reserve_bytes_per_logit": 14,
        "loss_reserve_explanation": "BF16 logits plus three FP32-sized buffers; a planning allocation, not exact concurrent lifetimes",
        "additional_gdn_fp32_reserve_gib_per_512_tokens": 1.0,
        "gate_activation_reserve_gib_per_1024_patches_per_call": 0.1,
        "cuda_workspace_allocator_reserve_gib": 2.0,
        "interpretation": "Planning allocations only. Neither a measured peak nor a guaranteed upper bound. Checkpointing and answer-position-only loss are not credited in the base budget.",
    }

    def scenario(resolution, nonimage_tokens=256, loops=2, answer_tokens=32):
        patch, merge = vision["patch_size"], vision["spatial_merge_size"]
        assert resolution % (patch * merge) == 0
        assert loops >= 2
        patches = (resolution // patch) ** 2
        visual_tokens = patches // merge**2
        sequence = visual_tokens + nonimage_tokens
        # Before the first gate there are no trainable operations in gate-only
        # training. The first repeated proposal therefore needs no input graph.
        active_vision = vision["depth"] - 16 + (loops - 2) * 4
        vision_slots = 16 * vision["hidden_size"] + 4 * vision["intermediate_size"]
        text_slots = 32 * text["hidden_size"] + 4 * text["intermediate_size"]
        components = {
            "frozen_checkpoint_including_mtp": frozen_gib,
            "gate_weights_gradients_adam": gate_state_gib,
            "vision_vector_activation_reserve": active_vision * patches * vision_slots * 2 / GIB,
            "decoder_vector_activation_reserve": text["num_hidden_layers"] * sequence * text_slots * 2 / GIB,
            "full_sequence_logits_loss_reserve": 14 * sequence * text["vocab_size"] / GIB,
            "gdn_additional_fp32_reserve": sequence / 512,
            "gate_activation_reserve": 0.1 * patches / 1024 * (loops - 1),
            "cuda_workspace_allocator_reserve": 2.0,
        }
        total = sum(components.values())
        answer_loss = 14 * answer_tokens * text["vocab_size"] / GIB
        return {
            "resolution": resolution,
            "loops": loops,
            "nonimage_tokens": nonimage_tokens,
            "patch_tokens": patches,
            "merged_visual_tokens": visual_tokens,
            "decoder_sequence_length": sequence,
            "autograd_active_vision_blocks_gate_only": active_vision,
            "components_gib": components,
            "planning_total_gib": total,
            "headroom_against_observed_free_gib": free_gib - total,
            "bf16_logits_mib": 2 * sequence * text["vocab_size"] / MIB,
            "fp32_logits_mib": 4 * sequence * text["vocab_size"] / MIB,
            "answer_only_loss_reserve_gib": answer_loss,
            "planning_total_with_answer_only_loss_gib": total - components["full_sequence_logits_loss_reserve"] + answer_loss,
            "one_dense_bf16_vision_attention_matrix_mib": 2 * vision["num_heads"] * patches**2 / MIB,
            "one_dense_fp32_vision_attention_matrix_mib": 4 * vision["num_heads"] * patches**2 / MIB,
            "vision_block_applications": vision["depth"] + 4 * (loops - 1),
        }

    report = {
        "method": "Analytical tensor sizes plus explicit activation/workspace planning allocations",
        "measured_cuda_training_peak": None,
        "source": inputs["source"],
        "gpu": inputs["gpu"],
        "checkpoint_groups": groups,
        "checkpoint_total_gib": frozen_gib,
        "regular_model_excluding_mtp_expected_weight_gib": regular_bytes / GIB,
        "regular_model_excluding_mtp_parameters": regular_parameters,
        "gate": gate,
        "assumptions": assumptions,
        "resolution_scenarios": [scenario(r, loops=k) for k in [2, 3] for r in [256, 384, 448, 512, 768, 1024]],
        "text_length_scenarios": [scenario(512, nonimage_tokens=t) for t in [128, 256, 512, 1024]],
        "standard_full_finetuning_parameter_state_only_gib": {
            "bf16_weights_and_gradients_fp32_adam_no_master": regular_parameters * 12 / GIB,
            "same_plus_fp32_master": regular_parameters * 16 / GIB,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Observed free VRAM: {free_gib:.3f} GiB")
    print(f"Checkpoint: {frozen_gib:.3f} GiB; regular non-MTP model: {regular_bytes/GIB:.3f} GiB")
    print(f"Gate: {gate['total']:,} parameters; parameter/gradient/Adam state: {gate_state_gib*1024:.3f} MiB")
    print("R   K  patches visual seq  planning_GiB headroom_GiB answer_only_GiB")
    for row in report["resolution_scenarios"]:
        print(f"{row['resolution']:4} {row['loops']:2} {row['patch_tokens']:7} {row['merged_visual_tokens']:6} {row['decoder_sequence_length']:4} {row['planning_total_gib']:12.3f} {row['headroom_against_observed_free_gib']:12.3f} {row['planning_total_with_answer_only_loss_gib']:15.3f}")
    print("Full-finetuning parameter states only:", report["standard_full_finetuning_parameter_state_only_gib"])
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
