"""Overlap independent microbatch-one graphs; accumulate in original order.

Weights stay read-only until every example finishes. Explicit per-example RoPE
positions avoid the VLM's mutable rope_deltas cache. No model RNG is permitted.
"""

import threading
from concurrent.futures import ThreadPoolExecutor

import torch


class ParallelExampleBackward:
    def __init__(self, model, parameters, workers=2):
        if workers != 2:
            raise ValueError("Only two concurrent microbatch-one graphs are supported")
        self.model = model
        self.parameters = tuple(parameters.values())
        self.local = threading.local()
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.warmed_up = False

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *_exception):
        self.close()

    def _example(self, item, window, loss_function):
        if not hasattr(self.local, "stream"):
            self.local.stream = torch.cuda.Stream()
        stream = self.local.stream
        stream.wait_stream(torch.cuda.default_stream())
        encoded = item["full"]
        position_ids, _ = self.model.model.get_rope_index(
            encoded["input_ids"],
            image_grid_thw=encoded["image_grid_thw"],
            attention_mask=encoded.get("attention_mask"),
            mm_token_type_ids=encoded.get("mm_token_type_ids"),
        )
        prepared = {**item, "full": {**encoded, "position_ids": position_ids}}
        with torch.cuda.stream(stream), torch.enable_grad():
            loss = loss_function(prepared)
            gradients = torch.autograd.grad(loss / window, self.parameters)
            event = torch.cuda.Event()
            event.record(stream)
        return loss.detach(), gradients, event

    def backward(self, items, loss_function):
        if any(isinstance(m, torch.nn.Dropout) and m.training and m.p for m in self.model.modules()):
            raise ValueError("Parallel examples require all stochastic dropout to be disabled")
        if not self.warmed_up:
            # PyTorch's lazily loaded CUDA linalg wrappers are not safe to
            # initialize simultaneously from two Python threads. This pass
            # neither accumulates .grad nor updates parameters or consumes RNG.
            with torch.enable_grad():
                loss = loss_function(items[0])
                torch.autograd.grad(loss / len(items), self.parameters)
            torch.cuda.synchronize()
            self.warmed_up = True
        # Per-call check: evaluation is never allowed to switch train/eval while
        # worker graphs are still running, and optimizer updates occur afterward.
        futures = [self.pool.submit(self._example, item, len(items), loss_function) for item in items]
        losses = []
        try:
            for future in futures:
                loss, gradients, event = future.result()
                torch.cuda.current_stream().wait_event(event)
                loss.record_stream(torch.cuda.current_stream())
                losses.append(loss)
                for parameter, gradient in zip(self.parameters, gradients, strict=True):
                    gradient.record_stream(torch.cuda.current_stream())
                    if parameter.grad is None:
                        parameter.grad = gradient
                    else:
                        parameter.grad.add_(gradient)
            return torch.stack(losses)
        except BaseException:
            for future in futures:
                future.cancel()
            self.pool.shutdown(wait=True, cancel_futures=True)
            raise
