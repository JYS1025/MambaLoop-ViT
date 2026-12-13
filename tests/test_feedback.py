import copy

import pytest
import torch
from torch import nn

from experiments.feedback.encoder import (
    Feedback,
    Window,
    apply_feedback,
    first_pass,
    grounding_loss,
    patch_targets,
)
from experiments.feedback.prepare import sample
from looped_vision.layout import native_to_raster_indices


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.weight = nn.Parameter(torch.randn(16, 16) * 0.02, requires_grad=False)

    def forward(self, x, **metadata):
        self.calls.append((id(self.weight), metadata["rotary"]))
        return x + torch.tanh(x @ self.weight)


def toy():
    torch.manual_seed(543)
    stack = nn.ModuleList([Block() for _ in range(6)])
    head = Feedback(16, 12, width=16, heads=2)
    w = Window(2, 4)
    meta = {"rotary": object()}
    x, h = first_pass(stack, torch.randn(20, 16), meta, w)
    q = torch.randn(7, 12)
    return stack, head, w, meta, x, h, q


def test_two_pass_identity_and_tied_transformer():
    stack, head, w, meta, x, h, q = toy()
    delta, logits = head(x, h, q)
    assert torch.count_nonzero(delta) == 0 and (logits.sigmoid() == 0.5).all()
    out = apply_feedback(stack, x, h, meta, w, delta, "loop")
    assert [len(block.calls) for block in stack] == [1, 1, 2, 2, 1, 1]
    for block in stack:
        assert all(call == (id(block.weight), meta["rotary"]) for call in block.calls)
    for arm, change in [("base", None), ("direct", delta)]:
        assert torch.equal(out, apply_feedback(stack, x, h, meta, w, change, arm))
    assert len(stack[2].calls) == 2


@pytest.mark.parametrize("arm", ["direct", "loop"])
def test_gradient_and_per_token_bound(arm):
    stack, head, w, meta, x, h, q = toy()
    decoder = nn.Linear(16, 3).requires_grad_(False)
    opt = torch.optim.AdamW(head.parameters(), lr=0.003)
    for i in range(2):
        opt.zero_grad()
        delta, g = head(x, h, q)
        out = apply_feedback(stack, x, h, meta, w, delta, arm)
        decoder(out).square().mean().backward()
        assert head.direction.weight.grad.norm() > 0
        assert all(p.grad is None for p in [*stack.parameters(), *decoder.parameters()])
        if i:
            assert g.isfinite().all() and head.score.weight.grad.norm() > 0
            assert head.visual[0].weight.grad.norm() > 0 and head.text[0].weight.grad.norm() > 0
        opt.step()
    delta, g = head(x, h, q)
    assert (delta.square().mean(-1).sqrt() <= head.max_relative).all()
    assert not torch.equal(delta, head(x, h, torch.randn_like(q))[0])
    assert (g.sigmoid() >= 0).all() and (g.sigmoid() <= 1).all()


def test_boxes_to_merged_patch_order():
    target = patch_targets([[0.25, 0.25, 0.75, 0.75]], 4, 8)
    raster = target[native_to_raster_indices(4, 8, 2)].reshape(4, 8)
    expected = torch.zeros(4, 8)
    expected[1:3, 2:6] = 1
    assert torch.equal(raster, expected)
    assert patch_targets([], 4, 8) is None
    assert patch_targets([[0, 0, 1, 1]], 4, 8) is None
    with pytest.raises(ValueError):
        patch_targets([[0, 0, 3, 1]], 4, 8)
    tiny = patch_targets([[0, 0, 0.0625, 0.125]], 4, 8)
    assert tiny.sum() == 0.25
    logits = torch.zeros_like(target, requires_grad=True)
    grounding_loss(logits, target).backward()
    assert (logits.grad[target == 1] < 0).all() and (logits.grad[target == 0] > 0).all()
    assert grounding_loss(logits, None) == 0


def test_question_selection_is_label_independent():
    source = {
        "image_id": "9",
        "id": "old",
        "image": "im.jpg",
        "image_sha256": "a",
        "dataset": "gqa",
        "source_split": "train",
        "question": "WHAT Color?",
    }
    qa = {
        k: {
            "imageId": "9",
            "question": q,
            "answer": "x",
            "types": {},
            "annotations": {"question": {}, "answer": {}},
        }
        for k, q in [("a", "what   color?"), ("b", "Where?"), ("c", "Who?"), ("d", "What?")]
    }
    alt = copy.deepcopy(qa)
    for v in alt.values():
        v["answer"] = "other"

    def selected(d):
        return [r["id"] for r in sample(d, [source], 3, "feedback-train-v1")]

    assert set(selected(qa)) == {"b", "c", "d"} and selected(qa) == selected(alt)
    with pytest.raises(ValueError):
        sample(qa, [source], 4, "feedback-train-v1")


def test_reject_packed_images_and_missing_question():
    _, head, _, _, x, h, q = toy()
    with pytest.raises(ValueError):
        head(x[None], h[None], q)
    with pytest.raises(ValueError):
        head(x, h, q[:0])


def test_question_and_target_have_separate_paths(monkeypatch):
    from types import SimpleNamespace

    from experiments.feedback.runtime import Questions
    from looped_vision.gqa_data import VQADataset

    texts = []

    def tokenize(text, **_kwargs):
        texts.append(text)
        return {"input_ids": torch.tensor([[3, 4, 5]])}

    def parent(_self, i):
        return {"profile": {"image_grid_thw": [[1, 4, 6]]}, "id": str(i)}

    monkeypatch.setattr(VQADataset, "__getitem__", parent)
    proc = SimpleNamespace(tokenizer=tokenize)
    rows = [
        {"question": "the same?", "source_split": "train", "answer": a, "boxes": b}
        for a, b in [("yes", []), ("no", [[0.0, 0.0, 0.5, 0.5]])]
    ]
    ds = Questions(rows, proc, {}, train=True)
    x, y = ds[0], ds[1]
    assert torch.equal(x["question_ids"], y["question_ids"])
    assert texts == ["the same?", "the same?"]
    assert x["target"] is None and y["target"] is not None
    assert "target" not in Questions(rows, proc, {})[1]
    with pytest.raises(ValueError):
        Questions([{**rows[0], "source_split": "val"}], proc, {}, train=True)


def test_restore_after_inference_error():
    from types import SimpleNamespace

    from experiments.feedback.inference import conditioned

    original = nn.Linear(1, 2)
    model = SimpleNamespace(model=SimpleNamespace(visual=original))
    fake = SimpleNamespace(
        model=model,
        vision=SimpleNamespace(config=None, spatial_merge_size=2, dtype=torch.float32, device="cpu"),
    )
    with (
        pytest.raises(RuntimeError, match="deliberate"),
        conditioned(fake, nn.Linear(1, 1), "loop", torch.tensor([4])),
    ):
        assert model.model.visual is not original
        raise RuntimeError("deliberate")
    assert model.model.visual is original


def test_common_selection_and_image_resampling():
    from experiments.feedback.statistics_gqa import paired, select_checkpoint

    scores = {
        "2000": {"direct": 0.50, "loop": 0.48},
        "8000": {"direct": 0.51, "loop": 0.45},
        "16000": {"direct": 0.45, "loop": 0.51},
    }
    assert select_checkpoint(scores) == "8000"
    stable = paired(["a", "a", "b"], [1.0, -1.0, 0.0])
    assert stable["ci95"] == [0.0, 0.0] and stable["ci97_5"] == [0.0, 0.0]
    assert paired(["a", "b", "c"], [1.0, -1.0, 0.0])["ci95"] == [-1.0, 1.0]
    with pytest.raises(ValueError):
        select_checkpoint({"4": {"direct": float("nan"), "loop": 0.47}})


def test_learning_rate_uses_full_schedule():
    from experiments.feedback.data import configuration
    from experiments.feedback.train import rate

    cfg = configuration()
    assert rate(cfg, 1) == pytest.approx(cfg["lr"] / cfg["warmup"])
    assert rate(cfg, cfg["warmup"]) == cfg["lr"]
    assert rate(cfg, cfg["examples"] // cfg["batch"]) == pytest.approx(cfg["lr"] * cfg["min_lr_ratio"])
    with pytest.raises(ValueError):
        rate(cfg, 0)


def test_rotate_gates_respects_rectangular_spatial_layout():
    from experiments.feedback.diagnose import change_gate

    h, w = 4, 6
    idx = native_to_raster_indices(h, w, 2)
    g = torch.arange(1, h * w + 1, dtype=torch.float32)[:, None] / 32
    direction = torch.arange(1, 1 + 3 * h * w, dtype=torch.float32).reshape(-1, 3)
    delta = direction * g
    for name, expected in [
        ("rotated", g[idx].reshape(h, w).flip((0, 1))),
        ("constant", g.mean().expand(h, w)),
    ]:
        result = change_gate(delta, g, name)
        restored = (result / direction)[idx, 0].reshape(h, w)
        torch.testing.assert_close(restored, expected)
    with pytest.raises(ValueError):
        change_gate(delta, torch.zeros_like(g), "rotated")


def test_intervention_never_uses_the_same_image_or_question():
    from experiments.feedback.diagnose import alternatives

    data = [
        {"image_id": im, "question": q}
        for im, q in [("a", "one"), ("a", "two"), ("b", " One "), ("c", "new"), ("d", "unique")]
    ]
    sizes = [2, 2, 2, 2, 3]
    choices = alternatives(data, sizes)
    assert choices == alternatives(data, sizes)
    for i, j in enumerate(choices):
        assert data[i]["image_id"] != data[j]["image_id"]
        assert data[i]["question"].lower().strip() != data[j]["question"].lower().strip()
        if i < 4:
            assert sizes[i] == sizes[j]
    with pytest.raises(ValueError):
        alternatives(data[:2], sizes[:2])


def test_merged_change_uses_native_groups_and_fractional_weights():
    from experiments.feedback.diagnose import foreground_delta, spatial_scores

    t = patch_targets([[0, 0, 0.25, 0.5]], 4, 8).flatten()
    value = {"gate": t, "rms": 0.5 * t, "merged_change": t.reshape(-1, 4).mean(1)}
    x = {
        "row": {"question_id": "q", "image_id": "i"},
        "grid": (1, 4, 8),
        "maps": {"direct": value, "loop": value},
    }
    metrics, maps = spatial_scores([x], {"q": [[0, 0, 0.25, 0.5]]})
    assert metrics[0]["direct_merged_change"] == 1
    assert metrics[0]["loop_gate_rotated"] == pytest.approx(-1 / 7)
    assert metrics[0]["direct_rms"] == 0.5
    assert maps[0]["direct_merged_change"] == [[1, 0, 0, 0], [0, 0, 0, 0]]
    assert foreground_delta(torch.tensor([2, 1, 0]), torch.tensor([1, 0.5, 0])) == pytest.approx(4 / 3)
    assert spatial_scores([x], {"q": []}) == ([], [])


def test_profile_counts_reused_blocks_and_restores_hooks():
    from experiments.feedback.profile import count_linears

    l = nn.Linear(4, 2, bias=True)
    a = torch.zeros(3, 4)
    with count_linears(l, l) as measured:
        l(a)
        l(a)
    l(a)
    assert measured == [48, 48]
    c = nn.Conv3d(2, 4, kernel_size=(2, 2, 2))
    with count_linears(c) as counted:
        c(torch.ones(5, 2, 2, 2, 2))
    assert counted == [2 * 2 * 8 * 5 * 4]


def test_reserve_evaluation_needs_full_selection_and_unchanged_heads(tmp_path):
    import json

    from experiments.feedback.evaluate import selection
    from looped_vision.gqa_data import file_hash, object_hash

    cfg = {"milestones": [2000, 8000]}
    output = tmp_path / "summary.json"
    ckpt = tmp_path / "heads_002000.pt"
    ckpt.write_bytes(b"model")
    values = {
        "role": "dev",
        "limited": False,
        "config_hash": object_hash(cfg),
        "questions": 1000,
        "selected": 2000,
        "losses": {"2000": {"direct": 0.5, "loop": 0.45}},
        "head_sha256": {"2000": file_hash(ckpt)},
    }
    output.write_text(json.dumps(values))
    with pytest.raises(ValueError, match="milestone"):
        selection(output, cfg, tmp_path, require_all=True)
    values["losses"]["8000"] = {"direct": 0.51, "loop": 0.45}
    output.write_text(json.dumps(values))
    assert selection(output, cfg, tmp_path, require_all=True) == 2000
    ckpt.write_bytes(b"different")
    with pytest.raises(ValueError, match="checkpoint"):
        selection(output, cfg, tmp_path, require_all=True)
    values["role"] = "final"
    output.write_text(json.dumps(values))
    with pytest.raises(ValueError, match="validation"):
        selection(output, cfg, tmp_path, require_all=True)


def test_checkpointed_native_layers_have_identical_input_gradients():
    from types import SimpleNamespace

    from experiments.feedback.replay import checkpointed_decoder

    class Dense(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(16, 16)

        def forward(self, x, position_embeddings, **kwargs):
            return self.layer((x + position_embeddings).tanh()) + x

    class Text(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Dense() for _ in range(4)])
            self.norm = nn.LayerNorm(16)
            self.config = SimpleNamespace(num_hidden_layers=4)

        def rotary_emb(self, x, p):
            return p[0].unsqueeze(-1) * 0.05

        def forward(self, x, p):
            y = x
            for layer in self.layers:
                y = layer(y, self.rotary_emb(y, p))
            return self.norm(y)

    model = Text().eval().requires_grad_(False)
    positions = torch.arange(72).reshape(3, 1, 24)
    a = torch.randn(1, 24, 16, requires_grad=True)
    b = a.detach().clone().requires_grad_()
    ref = model(a, positions)
    candidate = checkpointed_decoder(model, b, positions)
    torch.testing.assert_close(ref, candidate, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(ref.sin().sum(), a)[0],
        torch.autograd.grad(candidate.sin().sum(), b)[0],
        atol=0,
        rtol=0,
    )
    with pytest.raises(ValueError):
        checkpointed_decoder(model.train(), b, positions)


def test_additional_evaluation_hashes_images_without_reading_answers():
    from experiments.feedback.replication import candidates

    source = {
        k: {"imageId": im, "answer": "irrelevant"}
        for k, im in [("a", "old"), ("b", "one"), ("c", "one"), ("d", "two"), ("e", "three")]
    }
    initial = candidates(source, {"old"}, {"d"})
    assert {im for im, _ in initial} == {"one", "three"} and len(initial) == 2
    for r in source.values():
        del r["answer"]
    assert candidates(dict(reversed(list(source.items()))), {"old"}, {"d"}) == initial


def test_portable_export_excludes_training_files_and_checks_integrity(tmp_path):
    import json

    from safetensors.torch import save_file

    from experiments.feedback.portable import FIELDS, MODEL_FIELDS, extract, unpack
    from looped_vision.gqa_data import file_hash
    from looped_vision.model_runtime import parameter_hash

    w = {"a": torch.clone(torch.Tensor([0.25]))}
    checksum = parameter_hash(w)
    source = {k: 1 for k in MODEL_FIELDS}
    cfg = {"base_sha256": "x", "start": 12, "stop": 20, "width": 128, "heads": 4, "max_relative": 0.2}
    old = {
        "adapter": {
            "rank": 8,
            "scope": "all",
            "initialization": "pissa",
            "alpha": 16,
            "init_cache": "hidden/path",
        },
        "training": {
            **dict.fromkeys(FIELDS, 1),
            "train_manifest": "hidden/manifest",
            "model_path": "hidden/model",
        },
        "loop": {"loops": 1},
    }
    ck = {"identity": {"config": old, "model": source}, "parameters": w, "optimizer": "hidden"}
    init = {"adapters": w, "adapter_sha256": checksum, "residual_sha256": "unused", "identity": {}}
    pair = {"identity": {"config": cfg, "base": {"base_adapter_sha256": checksum}}, "seen": 2000, "heads": w}
    meta, tensors = extract(ck, init, pair)
    assert "hidden" not in json.dumps(meta)
    path = tmp_path / "visual_feedback.safetensors"
    save_file(tensors, path)
    meta["file_sha256"] = file_hash(path)
    (tmp_path / "config.json").write_text(json.dumps(meta))
    _, blocks = unpack(tmp_path)
    assert torch.equal(blocks["heads"]["a"], w["a"])
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="damaged"):
        unpack(tmp_path)


def test_entry_uses_only_earlier_features_and_traverses_each_block_once():
    from types import SimpleNamespace

    from experiments.feedback.encoder import run_blocks
    from experiments.feedback.entry import Entry

    torch.manual_seed(41)
    stack = nn.ModuleList([Block() for _ in range(7)])
    meta = {"rotary": object()}
    tower = SimpleNamespace(blocks=stack, patch_embed=nn.Identity(), merger=nn.Identity())
    word = nn.Embedding(20, 12).requires_grad_(False)
    model = SimpleNamespace(model=SimpleNamespace(get_input_embeddings=lambda: word))
    engine = SimpleNamespace(vision=tower, window=Window(3, 5), model=model, _layout=lambda grid: (0, meta))
    controller = Entry(engine)
    head = Feedback(16, 12, width=16, heads=2)
    pixels = torch.randn(12, 16)
    q = torch.tensor([13, 12, 4])
    prefix = controller.observe(pixels, (1, 4, 3))
    assert [len(b.calls) for b in stack] == [1, 1, 1, 0, 0, 0, 0]
    assert controller.split == 1
    merged, _, delta = controller.merge(prefix, q, head)
    assert [len(b.calls) for b in stack] == [1] * 7
    assert torch.count_nonzero(delta) == 0
    assert torch.equal(merged, run_blocks(stack, pixels, meta, 0, len(stack)))
    assert torch.equal(prefix.earlier, stack[0](pixels, **meta))
    merged.square().sum().backward()
    assert head.direction.weight.grad.norm() > 0
    assert all(b.weight.grad is None for b in stack)


def test_placement_control_requires_paired_examples():
    from experiments.feedback.entry_stats import entry_summary

    item = {"question_id": "1", "image_id": "2", "entry_correct": 1, "entry_nll": 0.1}
    ref = {**item}
    for name in ("base", "direct", "loop"):
        ref.update({name + "_correct": 0, name + "_nll": 0.3})
    metrics = entry_summary([item], [ref])
    assert metrics["comparisons"]["loop_minus_entry"]["accuracy_pp"]["estimate"] == -100
    with pytest.raises(ValueError):
        entry_summary([item], [{**ref, "question_id": "2"}])


def test_portable_input_control_and_alternate_heads_are_distinct(tmp_path):
    import json
    from types import SimpleNamespace

    from safetensors.torch import save_file

    from experiments.feedback.controls import EXTRA, FORMAT, STEPS, attach, packed
    from looped_vision.gqa_data import file_hash
    from looped_vision.model_runtime import parameter_hash

    def build(_cfg):
        return Feedback(16, 12, width=16, heads=2)

    engine = SimpleNamespace(new_head=build)
    weights = {}
    for name in EXTRA:
        model = build(None)
        weights.update({name + "." + k: v for k, v in model.state_dict().items()})
    cfg = tmp_path / "config.json"
    cfg.write_text("{}")
    file = tmp_path / "controls.safetensors"
    save_file(weights, file)
    info = {
        "format": FORMAT,
        "selected": STEPS,
        "weights": file_hash(file),
        "primary": file_hash(cfg),
        "parameters": parameter_hash(weights),
    }
    (tmp_path / "controls.json").write_text(json.dumps(info))
    heads = attach(engine, {}, [*EXTRA, "direct", "loop"], packed(tmp_path))
    assert set(heads) == set(EXTRA)
    for arm, head in heads.items():
        assert not head.training and not any(p.requires_grad for p in head.parameters())
        assert all(torch.equal(v, weights[arm + "." + k]) for k, v in head.state_dict().items())
    cfg.write_text("changed")
    with pytest.raises(ValueError):
        packed(tmp_path)


def test_grouped_images_preserves_question_order_and_rejects_labels(monkeypatch):
    from experiments.feedback.evaluate import grouped_images, scoring_item

    # Exercise the sampler without forking the multithreaded test runner.
    monkeypatch.setattr(
        "experiments.feedback.evaluate.DataLoader", lambda ds, sampler, **_: map(ds.__getitem__, sampler)
    )

    class Samples(list):
        pass

    ds = Samples()
    ds.records = [{"id": q, "image_id": img} for q, img in zip("1234", "baba", strict=True)]
    for r in ds.records:
        prompt = {"input_ids": torch.tensor([1]), "pixel_values": torch.ones(1)}
        ds.append(
            {
                "id": r["id"],
                "profile": {"image_grid_thw": [[1, 2, 4]]},
                "prompt": prompt,
                "full": {**prompt, "labels": torch.tensor([9])},
            }
        )
    out = list(grouped_images(ds))
    assert [(i, fresh) for i, _, _, _, fresh in out] == [(1, True), (3, False), (0, True), (2, False)]
    restored = [None] * len(ds)
    for i, row, batch, grid, _ in out:
        assert grid == (1, 2, 4)
        item = scoring_item(row, batch, {})
        assert set(item["prompt"]) == {"input_ids"}
        assert set(item["full"]) == {"input_ids", "labels"}
        restored[i] = item["question_id"]
    assert restored == list("1234")
    ds[0]["prompt"]["labels"] = torch.tensor([9])
    with pytest.raises(ValueError, match="labels"):
        list(grouped_images(ds))
