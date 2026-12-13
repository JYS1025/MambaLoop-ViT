"""Exact-shape CUDA replay for teacher-forced NLL and unpadded greedy generation.

Only one shape is live at a time. Recompute multimodal positions for every
prompt. The generation path discards tokens after the first stop and delegates
to native generation whenever the short prefix is incomplete.
"""

import torch

from .replay import prompt_state, task_loss


class FrozenDecoder:
    def __init__(self, model, *, greedy=False, length=6):
        self.model = model
        self.greedy = greedy
        self.length = length
        self.graph = None
        self.shape = None
        gc = model.generation_config
        ids = gc.eos_token_id
        self.stop = ids if isinstance(ids, list) else [ids]
        if gc.num_beams not in (None, 1) or gc.repetition_penalty not in (1.0, None) or self.stop != [248044]:
            raise ValueError("Unsupported generation configuration")

    def core(self):
        lm = self.model.model.language_model
        mask = {"full_attention": None, "linear_attention": None}
        result = lm(
            inputs_embeds=self.inputs,
            position_ids=self.pos,
            attention_mask=mask,
            use_cache=self.greedy,
            return_dict=True,
        )
        if not self.greedy:
            return result.last_hidden_state
        tokens = []
        for j in range(self.length):
            logits = self.model.lm_head(result.last_hidden_state[:, -1:]).float()
            idx = logits.argmax(-1)
            tokens.append(idx)
            if j + 1 < self.length:
                result = lm(
                    input_ids=idx,
                    position_ids=self.pos[:, :, -1:] + (j + 1),
                    attention_mask=mask,
                    past_key_values=result.past_key_values,
                    use_cache=True,
                    return_dict=True,
                )
        return torch.cat(tokens, dim=1)

    def prepare(self, batch):
        if self.greedy == ("labels" in batch):
            raise ValueError("Incorrect prompt vs teacher-forced sequence")
        self.token, self.mask, self.positions = prompt_state(self.model, batch)
        self.batch = batch

    def apply(self, features):
        if torch.is_grad_enabled():
            raise RuntimeError("Use only for evaluation")
        emb = self.token.masked_scatter(self.mask, features.to(self.token.dtype))
        if self.shape != emb.shape:
            self.graph = None
            self.pos = self.positions.clone()
            self.inputs = emb.clone()
            self.shape = emb.shape
            self.core()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = self.core()
        self.pos.copy_(self.positions)
        self.inputs.copy_(emb)
        self.graph.replay()
        if not self.greedy:
            return task_loss(self.model, self.batch, self.out)
        ids = self.out[0].tolist()
        for i, k in enumerate(ids):
            if k in self.stop:
                return ids[: i + 1]
        return None
