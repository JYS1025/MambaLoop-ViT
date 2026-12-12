"""Cache identical dequantized weights for frozen NF4 input-gradient products.

The NF4 forward operator, packed weights, quantization state and compute dtype
are untouched. Only repeated calls to bnb.functional.dequantize_4bit for the
same immutable weight are memoized. Trainable tensors and explicit output
buffers always use the original implementation.
"""

from contextlib import contextmanager


@contextmanager
def frozen_nf4_backward_cache(model, *, enabled=False, max_bytes=4 * 2**30):
    diagnostics = {"enabled": enabled, "hits": 0, "misses": 0, "bytes": 0, "entries": 0}
    if not enabled:
        yield diagnostics
        return
    import bitsandbytes as bnb
    from bitsandbytes import functional as functions

    allowed = {}
    for module in model.modules():
        if isinstance(module, bnb.nn.Linear4bit):
            weight = module.weight
            if weight.requires_grad:
                raise ValueError("Only fully frozen quantized modules may use the NF4 cache")
            allowed[(weight.data_ptr(), id(weight.quant_state))] = weight
    original = functions.dequantize_4bit
    cache = {}

    def cached(tensor, quant_state=None, *args, **kwargs):
        identity = (tensor.data_ptr(), id(quant_state))
        weight = allowed.get(identity)
        if weight is None or args or kwargs.get("out") is not None or tensor.requires_grad:
            return original(tensor, quant_state, *args, **kwargs)
        if weight.requires_grad:
            raise RuntimeError("A cached NF4 weight became trainable")
        key = (
            identity,
            weight._version,
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tuple(sorted(kwargs.items())),
        )
        if key in cache:
            diagnostics["hits"] += 1
            return cache[key]
        diagnostics["misses"] += 1
        result = original(tensor, quant_state, **kwargs)
        size = result.numel() * result.element_size()
        if diagnostics["bytes"] + size <= max_bytes:
            cache[key] = result
            diagnostics["bytes"] += size
            diagnostics["entries"] = len(cache)
        return result

    functions.dequantize_4bit = cached
    try:
        yield diagnostics
    finally:
        functions.dequantize_4bit = original
        cache.clear()
