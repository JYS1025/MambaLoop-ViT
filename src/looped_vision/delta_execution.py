"""Optional graph execution of the unchanged FP32 DeltaNet reference operations.

This is a training-only execution policy, not an alternative attention algorithm.
Generation/cache updates retain the upstream function. Each shape is traced
independently, so Python shape-dependent branches are never reused incorrectly.
"""

import inspect
from contextlib import contextmanager

import torch
from torch.nn import functional as F


def stacked_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    *,
    chunk_size=64,
    use_qk_l2norm_in_kernel=False,
):
    """Same operations as pinned HF reference; unbind/stack replaces slice writes.

    Adapted from Transformers 5.22.1, commit 446a570e62b04a89ea001604ada7366baac2ea67,
    modeling_qwen3_5.py torch_chunk_gated_delta_rule (Apache-2.0). The algebra,
    dtype casts, triangular solves and recurrence order are unchanged. This
    avoids the large zero-filled SliceBackward/CopySlices intermediates.
    """
    from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

    initial_dtype = query.dtype
    batch_size, sequence_length, _, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, g)
    ]
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query = query * k_head_dim**-0.5
    pad = (chunk_size - sequence_length % chunk_size) % chunk_size
    query, key, value = [F.pad(x, (0, 0, 0, pad)) for x in (query, key, value)]
    beta, decay = [F.pad(x, (0, pad)) for x in (beta, decay)]
    v_beta, k_beta = value * beta.unsqueeze(-1), key * beta.unsqueeze(-1)
    query, key, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, k_beta, v_beta)
    ]
    decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)
    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
    cum_decay = decay.cumsum(dim=3)
    pairwise = (cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)).masked_fill(upper, float("-inf")).exp()
    system = (k_beta @ key.transpose(-1, -2)) * pairwise
    attention = (query @ key.transpose(-1, -2)) * pairwise
    decayed_key = k_beta * cum_decay.exp().unsqueeze(-1)
    values = torch.linalg.solve_triangular(system, v_beta, upper=False, unitriangular=True)
    keys = torch.linalg.solve_triangular(system, decayed_key, upper=False, unitriangular=True)
    state = torch.zeros(
        (batch_size, num_v_heads, k_head_dim, v_head_dim), dtype=values.dtype, device=values.device
    )
    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]
    outputs = []
    chunks = zip(
        values.unbind(2),
        keys.unbind(2),
        query.unbind(2),
        attention.unbind(2),
        chunk_decay.unbind(2),
        key.unbind(2),
        strict=True,
    )
    for proposed, state_key, q, attn, decay_factor, k in chunks:
        delta = proposed - state_key @ state
        inter = q @ state
        # The reference writes each output into an FP32 zeros_like(values).
        outputs.append((inter + attn @ delta).to(values.dtype))
        state = state * decay_factor + k.transpose(-1, -2) @ delta
    output = torch.stack(outputs, dim=2).reshape(batch_size, num_v_heads, -1, v_head_dim)
    return (
        output[:, :, :sequence_length]
        .transpose(1, 2)
        .to(initial_dtype, memory_format=torch.contiguous_format)
    )


@contextmanager
def delta_execution(backend="reference"):
    if backend not in {"reference", "script", "stack"}:
        raise ValueError("Unsupported DeltaNet execution backend")
    diagnostics = {"backend": backend, "traced_shapes": []}
    if backend == "reference":
        yield diagnostics
        return
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    original = qwen.torch_chunk_gated_delta_rule
    if backend == "stack":

        def training_only(query, key, value, g, beta, **kwargs):
            if (
                not torch.is_grad_enabled()
                or kwargs.get("initial_state") is not None
                or kwargs.get("output_final_state", False)
                or kwargs.get("cu_seqlens") is not None
            ):
                return original(query, key, value, g=g, beta=beta, **kwargs)
            result = stacked_delta_rule(
                query,
                key,
                value,
                g,
                beta,
                chunk_size=kwargs.get("chunk_size", 64),
                use_qk_l2norm_in_kernel=kwargs.get("use_qk_l2norm_in_kernel", False),
            )
            return result, None

        qwen.torch_chunk_gated_delta_rule = training_only
        try:
            yield diagnostics
        finally:
            qwen.torch_chunk_gated_delta_rule = original
        return
    reference = inspect.unwrap(original)
    cache = {}
    old_gpu_fusion = torch._C._jit_can_fuse_on_gpu()
    old_profiling = torch._C._jit_set_profiling_executor(False)
    old_autocast_pass = torch._C._jit_set_autocast_mode(False)
    old_executor_optimization = torch._C._get_graph_executor_optimize()
    # The legacy JIT autodiff subgraph pass mishandles mixed FP32/BF16 matmul
    # gradients. Execute the traced ATen operators with native autograd instead.
    torch._C._set_graph_executor_optimize(False)
    torch._C._jit_override_can_fuse_on_gpu(False)

    def execute(query, key, value, g, beta, **kwargs):
        if kwargs.get("initial_state") is not None or kwargs.get("output_final_state", False):
            return original(query, key, value, g=g, beta=beta, **kwargs)
        if kwargs.get("cu_seqlens") is not None:
            return original(query, key, value, g=g, beta=beta, **kwargs)
        normalize = kwargs.get("use_qk_l2norm_in_kernel", False)
        chunk = kwargs.get("chunk_size", 64)
        tensors = (query, key, value, g, beta)
        signature = (
            tuple(
                (tuple(x.shape), tuple(x.stride()), str(x.dtype), str(x.device), x.requires_grad)
                for x in tensors
            ),
            normalize,
            chunk,
            torch.is_autocast_enabled(),
            torch.is_grad_enabled(),
        )
        if signature not in cache:

            def body(q, k, v, decay, rate):
                return reference(
                    q,
                    k,
                    v,
                    decay,
                    rate,
                    chunk_size=chunk,
                    output_final_state=False,
                    use_qk_l2norm_in_kernel=normalize,
                )[0]

            cache[signature] = torch.jit.trace(body, tensors, check_trace=False)
            diagnostics["traced_shapes"].append({"q": list(query.shape), "dtype": str(query.dtype)})
        return cache[signature](*tensors), None

    qwen.torch_chunk_gated_delta_rule = execute
    try:
        yield diagnostics
    finally:
        qwen.torch_chunk_gated_delta_rule = original
        torch._C._jit_override_can_fuse_on_gpu(old_gpu_fusion)
        torch._C._jit_set_profiling_executor(old_profiling)
        torch._C._jit_set_autocast_mode(old_autocast_pass)
        torch._C._set_graph_executor_optimize(old_executor_optimization)
