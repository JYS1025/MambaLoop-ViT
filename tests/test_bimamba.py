"""CPU validation of proposal, layout, controlled mixing and update semantics."""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.bimamba import model
from experiments.bimamba.prepare import groups
from experiments.bimamba.statistics import HEADS, NAMES, summarize
from experiments.bimamba.verify import disjoint
from experiments.feedback.encoder import Feedback, Window, grounding_loss, run_blocks
from looped_vision.layout import native_to_raster_indices


class Frozen(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 8, bias=False).requires_grad_(False)
        self.calls = []

    def forward(self, x, **metadata):
        self.calls.append((id(self.proj.weight), metadata["position"]))
        return x + self.proj(x) * 0.12


def case():
    torch.manual_seed(350)
    blocks = nn.ModuleList([Frozen() for _ in range(4)])
    window = Window(1, 3)
    metadata = {"position": object()}
    x = torch.randn(24, 8)
    h = run_blocks(blocks, x, metadata, 1, 3)
    seen = SimpleNamespace(first=h, entry=x, metadata=metadata)
    ids = torch.randn(6, 12)
    return blocks, window, seen, ids, (1, 4, 6)


@pytest.mark.parametrize("arm", ["direct", "loop"])
def test_gate_starts_exact_and_trains_through_frozen_tower(arm):
    args = case()
    blocks, _, seen, *_ = args
    head = model.Head(8, 12, "mlp")
    out = head(*args, arm)
    assert torch.equal(out.state(), seen.first)
    assert torch.equal(out.gate, torch.full_like(out.gate, -2).sigmoid())
    calls = 1 if arm == "direct" else 2
    assert [len(b.calls) for b in blocks] == [0, calls, calls, 0]
    for b in blocks:
        assert all(t == (id(b.proj.weight), seen.metadata["position"]) for t in b.calls)
    before = copy.deepcopy(head.accept.scan.state_dict())
    opt = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0)
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        out = head(*args, arm)
        loss = blocks[-1](out.state(), **seen.metadata).square().mean()
        mask = torch.arange(24).reshape(-1, 1) % 2
        (loss + 0.05 * grounding_loss(out.location_logits, mask.float())).backward()
        opt.step()
    assert torch.isfinite(out.gate).all() and (out.gate >= 0).all() and (out.gate <= 1).all()
    assert torch.equal(out.state(torch.zeros_like(out.gate)), seen.first)
    assert not torch.equal(out.state(), seen.first)
    for side in ("left", "right"):
        assert any(
            not torch.equal(v, before[k])
            for k, v in head.accept.scan.state_dict().items()
            if k.startswith(side)
        )
        assert getattr(head.accept.scan, side)[0].weight.grad.abs().max() > 0
    assert all(p.grad is None for p in blocks.parameters())


def test_matched_proposal_separates_box_classifier_from_update():
    torch.manual_seed(99)
    baseline = Feedback(8, 12)
    torch.manual_seed(99)
    proposal = model.Proposal(8, 12)
    with torch.no_grad():
        proposal.direction.weight.normal_(std=0.05)
        proposal.score.weight.uniform_(-0.1, 0.1)
        baseline.load_state_dict(proposal.state_dict())
    _, _, seen, q, _ = case()
    args = (seen.entry, seen.first, q)
    original, g = baseline(*args)
    z, d, logits = proposal(*args)
    torch.testing.assert_close(logits, g)
    torch.testing.assert_close(original, d * logits.sigmoid())
    with torch.no_grad():
        proposal.score.bias.add_(7)
    new_z, new_d, new_logits = proposal(*args)
    assert torch.equal(z, new_z) and torch.equal(d, new_d)
    assert not torch.equal(logits, new_logits)
    assert d.abs().max() <= 0.2


def test_mlp_has_no_order_effect_and_rejects_bad_scan():
    gate = model.Acceptance(8, "mlp")
    nn.init.normal_(gate.readout.weight, std=0.1)
    args = (torch.randn(24, 8), torch.randn(24, 8), torch.randn(24, 128), (1, 4, 6))
    torch.testing.assert_close(gate(*args), gate(*args, shuffle=torch.randperm(24)), rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError):
        gate(*args, shuffle=torch.zeros(24, dtype=torch.long))
    with pytest.raises(ValueError):
        gate(*args[:3], (2, 2, 6))
    with pytest.raises(TypeError):
        model.Proposal(8, 12)(args[0].half(), args[1], torch.randn(6, 12))


def test_directional_order_and_batch_isolation(monkeypatch):
    class Prefix(nn.Module):
        def forward(self, x):
            return x.cumsum(dim=1)

    monkeypatch.setattr(model, "mixer", lambda kind: Prefix())
    gate = model.Acceptance(8, "bimamba")
    raster = torch.randn(2, 24, 128)
    result = gate.scan(raster)
    torch.testing.assert_close(result[1], gate.scan(raster[1:])[0])
    torch.testing.assert_close(result[:, :, :128], raster.cumsum(dim=1))
    torch.testing.assert_close(result[:, :, 128:], raster.flip(1).cumsum(dim=1).flip(1))
    h = torch.randn(24, 8)
    latent = torch.randn(24, 128)
    order = native_to_raster_indices(4, 6, 2)
    nn.init.normal_(gate.readout.weight, std=0.05)
    z = gate.norm(gate.features(torch.cat([h / model.rms(h), torch.zeros_like(h)], -1)) + latent)
    forward = z[order].cumsum(0)
    backward = z[order].flip(0).cumsum(0).flip(0)
    expected = gate.readout(gate.fusion(torch.cat([forward, backward], -1))).sigmoid()
    actual = gate(h, torch.zeros_like(h), latent, (1, 4, 6))
    torch.testing.assert_close(actual[order], expected)


def test_gate_reserve_excludes_images_ids_unbalanced_and_text_duplicates():
    def sample(im, q, bal=True):
        return {"imageId": im, "question": q, "isBalanced": bal}

    source = {
        "d": sample(8, "What room?"),
        "a": sample(8, "what   ROOM?"),
        "e": sample(8, "hello?"),
        "c": sample(9, "same image"),
        "b": sample(10, "duplicate id"),
        "f": sample(11, "ignore", False),
    }
    assert groups(source, [{"id": "b", "image_id": "9"}]) == {"8": ["a", "e"]}


def test_answer_change_is_distinct_from_a_score_change(monkeypatch):
    from contextlib import nullcontext

    from experiments.feedback import evaluate

    # Both guesses are wrong. Whitespace alone must not count as a change.
    names = ("ref", "mean", "shuffled", "full")
    features = dict(zip(names, torch.tensor([0, 1, 0, 2], dtype=torch.bfloat16), strict=True))
    item = {
        "question_id": "q",
        "image_id": "i",
        "pixels": torch.zeros(1),
        "prompt": {"input_ids": torch.zeros(1, 2)},
        "losses": dict.fromkeys(names, 0.5),
        "features": features,
    }
    tokenizer = SimpleNamespace(decode=lambda ids, **_: ["cat", "cat ", "dog"][ids[0]])
    ds = SimpleNamespace(
        records=[{"id": "q", "answer": "car"}], processor=SimpleNamespace(tokenizer=tokenizer)
    )
    monkeypatch.setattr(evaluate, "cuda_batch", lambda x: x)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda t: t)
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(evaluate, "native_tokens", lambda engine, data, pixels, f, cap: [int(f)])
    (row,) = evaluate.score_answers(
        [item],
        ds,
        None,
        {"max_new_tokens": 1},
        {},
        True,
        names=names,
        comparisons=[(k, "ref") for k in names[1:]],
    )
    assert row["mean_answer_changed"] == 0 and row["mean_visual_equal"] == 0
    assert row["shuffled_visual_equal"] == 1 and row["shuffled_answer_changed"] == 0
    assert row["full_answer_changed"] == 1 and row["ref_correct"] == row["full_correct"] == 0
    assert not {"cat", "car", "dog"}.intersection(row.values())


def test_image_cluster_bootstrap_and_effects():
    rows = []
    # Three questions but only two independent images. The first image is
    # split between a gain and loss, so its net effect is always zero.
    for j, image in enumerate(["a", "a", "b"]):
        row = {"question_id": str(j), "image_id": image}
        for k in NAMES:
            hit = (j != 1) if k == "bimamba_loop" else (j == 1)
            row[k + "_correct"] = int(hit)
            row[k + "_nll"] = 0.3 if hit else 0.7
            if k in HEADS:
                for name, x in [
                    ("gate", 0.25),
                    ("std", 0.1),
                    ("candidate", 0.4),
                    ("accepted", 0.1),
                    ("open_fraction", 0.0),
                    ("close_fraction", 0.0),
                ]:
                    row[k + "_" + name] = x
        for key, n in [("mean", 0.2), ("full", -0.1), ("shuffled", 0)]:
            prefix = "intervene_" + key + "_"
            row[prefix + "nll"] = row["bimamba_loop_nll"] + n
            row[prefix + "correct"] = 1 if key == "full" else row["bimamba_loop_correct"]
            row[prefix + "visual_equal"] = int(key == "shuffled")
            row[prefix + "answer_changed"] = int(j == 1 and key != "shuffled")
        rows.append(row)
    result = summarize(rows, dev=True)
    diff = result["comparisons"]["bimamba_loop_minus_bimamba_direct"]
    assert (diff["gains"], diff["losses"]) == (2, 1)
    assert diff["accuracy_pp"]["estimate"] == pytest.approx(100 / 3)
    assert diff["accuracy_pp"]["ci95"] == [0, 100]
    assert result["difference_of_loop_effects"]["accuracy_pp"] == diff["accuracy_pp"]
    changes = result["interventions"]
    assert changes["mean"]["nll"]["estimate"] == pytest.approx(0.2)
    assert changes["shuffled"]["nll"]["ci97_5"] == [0, 0]
    assert changes["shuffled"]["equal_visual_inputs"] == 3
    assert changes["mean"]["changed_answers"] == 1 and changes["mean"]["gains"] == 0
    assert changes["full"]["gains"] == 1
    with pytest.raises(ValueError, match="Inconsistent intervention"):
        summarize([{**rows[0], "intervene_shuffled_answer_changed": 1}, *rows[1:]], dev=True)
    disjoint(rows, [{"image_id": "c", "question_id": "d"}])
    with pytest.raises(ValueError, match="image_id"):
        disjoint(rows, [{"image_id": "a", "question_id": "d"}])
    with pytest.raises(ValueError, match="question_id"):
        disjoint(rows, [{"image_id": "c", "question_id": "2"}])
    with pytest.raises(ValueError):
        summarize(rows + [rows[-1]])
    with pytest.raises(ValueError):
        summarize([{**rows[0], "mlp_loop_accepted": 0.6}])
    with pytest.raises(ValueError):
        summarize([{**rows[0], "mlp_direct_gate": float("nan")}])


@pytest.mark.parametrize("arm", ["direct", "loop", "mlp_direct", "mlp_loop"])
def test_generation_uses_the_same_image_features_as_profiling(arm):
    from experiments.bimamba.inference import conditioned, encode
    from experiments.feedback.runtime import Encoder

    blocks, window, seen, words, grid = case()
    vision = SimpleNamespace(
        config=None,
        spatial_merge_size=2,
        dtype=torch.float32,
        device="cpu",
        blocks=blocks,
        merger=nn.Linear(8, 8),
    )
    trunk = SimpleNamespace(visual=vision, get_input_embeddings=lambda: nn.Embedding.from_pretrained(words))
    engine = Encoder.__new__(Encoder)
    engine.vision, engine.window, engine.model = vision, window, SimpleNamespace(model=trunk)
    engine.observe = lambda *_: seen
    head = model.Head(8, 12, "mlp") if arm in HEADS else Feedback(8, 12)
    with torch.no_grad():
        getattr(head, "proposal", head).direction.weight.normal_(std=0.05)
        ids, pixels = torch.arange(len(words)), seen.entry
        expected = encode(engine, head, arm, ids, grid, pixels)
        with conditioned(engine, head, arm, ids) as wrapper:
            output = wrapper.model.visual(pixels, torch.tensor([grid]))
        assert torch.equal(expected, output.pooler_output)
        assert not torch.equal(expected, vision.merger(blocks[-1](seen.first, **seen.metadata)))
        assert trunk.visual is vision


def test_conditioned_vision_restored_even_after_error():
    from experiments.bimamba.inference import conditioned

    layer = nn.Linear(8, 8)
    model_stub = SimpleNamespace(model=SimpleNamespace(visual=layer))
    engine = SimpleNamespace(
        model=model_stub,
        vision=SimpleNamespace(config=object(), spatial_merge_size=2, dtype=torch.float32, device="cpu"),
    )
    with (
        pytest.raises(ValueError, match="single question"),
        conditioned(engine, model.Head(8, 12, "mlp"), "mlp_loop", torch.tensor([3])) as m,
    ):
        assert m.model.visual is not layer
        m.model.visual(None, torch.zeros(2, 3))
    assert engine.model.model.visual is layer


def test_question_shuffle_controls_static_foreground_and_rejects_cross_image_pairings():
    from experiments.bimamba.probe_stats import probe_summary, shift_questions

    rows = []
    for image, count in (("a", 4), ("b", 2)):
        questions = [f"{image}{i}" for i in range(count)]
        for query, alternate in shift_questions(questions):
            row = {"question_id": query, "image_id": image, "other_id": alternate, "positions": 16}
            for key in NAMES:
                row[key] = row[key + "_other"] = 0.5
            row["bimamba_loop"] = 1.0 if image == "a" else 0.0
            rows.append(row)
    report = probe_summary(rows)
    # Equal weighting of two images, even when the first has more questions.
    assert report["images"] == 2 and report["questions"] == 6
    assert report["models"]["bimamba_loop"]["auc"] == pytest.approx(0.5)
    assert report["models"]["base"]["question_effect"]["ci95"] == [0, 0]
    with pytest.raises(ValueError):
        probe_summary([{**rows[0], "other_id": rows[-1]["question_id"]}, *rows[1:]])
    with pytest.raises(ValueError):
        probe_summary([{**rows[0], "base_other": 0.8}, *rows[1:]])


def test_location_prior_keeps_the_norm_and_rotates_only_patch_locations():
    from experiments.bimamba.location import redistribute

    order = native_to_raster_indices(4, 6, 2)
    gate = torch.linspace(0, 1, 24)[:, None]
    weight = torch.linspace(0.01, 4, 24, dtype=torch.float64)[:, None]
    loc = torch.arange(24).float()[:, None] / 4
    raster = loc[order].view(4, 6)
    assert torch.equal(loc.flip(0)[order].view(4, 6), raster.flip((0, 1)))
    for prior in (loc, loc.flip(0)):
        g = redistribute(gate, prior, weight)
        assert g.dtype == gate.dtype and g.min() == 0 and g.max() == 1
        assert not torch.equal(g, gate)
        before = (weight * gate.double().square()).sum()
        after = (weight * g.double().square()).sum()
        torch.testing.assert_close(after, before, rtol=1e-6, atol=0)
        assert torch.equal(g, redistribute(gate, prior + 4, weight))
    assert torch.equal(gate, redistribute(gate, loc * 0, weight))
    assert torch.equal(gate, redistribute(gate, loc, weight * 0))
    assert torch.equal(gate * 0, redistribute(gate * 0, loc, weight))
    with pytest.raises(ValueError):
        redistribute(gate, loc, -weight)
    with pytest.raises(ValueError):
        redistribute(gate, loc.flatten(), weight)
    with pytest.raises(ValueError):
        redistribute(gate, loc * float("nan"), weight)


def test_location_screen_requires_all_controls_and_matches_the_original():
    from experiments.bimamba.statistics import LOCATION, location_summary

    row = {"question_id": "q", "image_id": "a"}
    ref = {**row, "bimamba_loop_correct": 0, "bimamba_loop_tokens": 2, "bimamba_loop_nll": 0.6}
    for k in ("ref", "rotated", *LOCATION.values()):
        guided = k == "guided"
        row[k + "_correct"] = int(guided)
        row[k + "_tokens"] = 2
        row[k + "_nll"] = 0.3 if guided else 0.6
        row[k + "_std"] = 0.1
        row[k + "_error"] = 1e-7
        row[k + "_coverage"] = 0.5 if guided else 0.4
        if k in ("guided", "rotated"):
            row[k + "_answer_changed"] = int(guided)
            row[k + "_visual_equal"] = 0
    assert location_summary([row], [ref])["qualifies"]
    for key, value in (("mlp_loop_correct", 1), ("direct_nll", 0.2), ("rotated_coverage", 0.5)):
        assert not location_summary([{**row, key: value}], [ref])["qualifies"]
    for key, value in (("ref_tokens", 3), ("guided_error", 1e-4), ("rotated_coverage", "")):
        with pytest.raises(ValueError):
            location_summary([{**row, key: value}], [ref])
