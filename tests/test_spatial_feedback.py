import pytest
import torch
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

from experiments.feedback.spatial_feedback import Layout, SpatialFeedback, axis_mass, sample_centers


@pytest.mark.parametrize("h,w", [(4, 8), (18, 28), (20, 20), (8, 4)])
def test_native_order_and_sampling_match_huggingface(h, w):
    world = Layout(h, w)
    image = torch.randn(1, 3, h * 16, w * 16)
    ref, gh, gw = Qwen2VLImageProcessor().patchify(image, 16, 2, 2)
    assert (gh, gw) == (h, w)
    assert torch.equal(ref[0], world.pixels(image))
    assert torch.equal(world.image(ref[0]), image)
    coordinates = torch.arange(h * w * 2).reshape(h, w, 2)
    assert torch.equal(world.raster(world.native(coordinates)), coordinates)


@pytest.mark.parametrize("mode", ["zero", "uniform"])
def test_empty_change_preserves_all_bits(mode):
    world = Layout(4, 8)
    pixels = world.pixels(torch.randn(1, 3, 64, 128))
    vectors = torch.randn(32, 16)
    gate = torch.rand(32, 1) if mode == "zero" else torch.full((32, 1), 0.1)
    step = SpatialFeedback.from_gate(world, gate, 0 if mode == "zero" else 0.35)
    assert step.uniform
    assert torch.equal(step.view(pixels), pixels)
    assert torch.equal(step.align(vectors), vectors)


def test_marginal_zoom_and_inverse_map():
    mass = axis_mass(torch.tensor([0.1, 0.1, 0.8, 0.1, 0.1]), 0.6)
    idx = sample_centers(mass, 64)
    assert torch.all(mass >= 0.4 / 5) and float(mass.sum()) == pytest.approx(1.0)
    assert torch.all((idx > 0) & (idx < 1)) and torch.all(idx[1:] > idx[:-1])
    assert ((idx > 0.4) & (idx < 0.6)).sum() > 64
    # The forward CDF evaluated at inverse samples recovers each output center.
    k = (idx * len(mass)).floor().long()
    mapped = (idx * len(mass) - k) * mass[k] + (mass.cumsum(0) - mass)[k]
    torch.testing.assert_close(mapped, (torch.arange(len(idx)) + 0.5) / len(idx), atol=2e-6, rtol=0)


def test_more_area_for_the_attended_region_and_no_new_pixels():
    world = Layout(8, 12, patch=8)
    img = torch.zeros(1, 3, 64, 96)
    img[:, :, 16:32, 24:40] = 1
    gate = torch.zeros(8, 12, 1)
    gate[2:4, 3:5] = 1
    plan = SpatialFeedback.from_gate(world, world.native(gate), 0.35)
    result = world.image(plan.view(world.pixels(img)))
    assert result.shape == img.shape
    assert 0 <= result.min() < result.max() <= 1
    assert result.sum() > img.sum() * 1.2
    assert torch.isfinite(plan.align(torch.randn(96, 4))).all()
    with pytest.raises(ValueError):
        axis_mass(torch.ones(3), 1)
    with pytest.raises(ValueError):
        Layout(3, 3)


def test_exploratory_selection_is_locked_before_reserved_scoring(tmp_path):
    import json

    from experiments.feedback.statistics_gqa import select_view
    from experiments.feedback.view_study import permitted

    losses = {"direct": 0.48, "last35": 0.46, "mix35": 0.46, "last60": 0.46, "mix60": 0.47}
    assert select_view(losses) == "mix35"
    with pytest.raises(ValueError):
        select_view({"last35": 0.46})
    meta = {
        "role": "dev",
        "questions": 1000,
        "improves_both": False,
        "chosen": "mix35",
        "screen": losses,
        "selected": 2000,
    }
    output = tmp_path / "summary.json"
    common = {"selected": 2000}
    output.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        permitted(output, common)
    meta["improves_both"] = True
    output.write_text(json.dumps(meta))
    assert permitted(output, common) == "mix35"
    with pytest.raises(ValueError):
        permitted(output, {"selected": 8000})


def test_screen_requires_improved_loss_and_greedy_accuracy():
    from experiments.feedback.statistics_gqa import VIEWS, summarize_views

    a = {"question_id": "a", "image_id": "i"}
    for k in VIEWS:
        a[k + "_correct"] = 0
        a[k + "_nll"] = 1.0
    a["guided_nll"] = 0.95
    assert not summarize_views([a])["improves_both"]
    a["guided_correct"] = 1
    metrics = summarize_views([a])
    assert metrics["improves_both"] and metrics["guided_minus"]["direct"]["gains"] == 1
    a["guided_nll"] = 1.0
    assert not summarize_views([a])["improves_both"]


def test_scale_pooling_is_aligned_and_preserves_relative_scale():
    from experiments.feedback.scale_study import match_rms, pool_fine

    values = torch.arange(1, 4 * 6 * 3 + 1, dtype=torch.float32).reshape(4, 6, 3)
    fine = values.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)
    fine = Layout(8, 12).native(fine)
    low = Layout(4, 6).native(values)
    assert torch.equal(pool_fine(fine, 4, 6), low)
    x = match_rms(low, low.flip(-1) * 3)
    torch.testing.assert_close(x.norm(dim=-1), low.norm(dim=-1))
    assert torch.isfinite(match_rms(low, torch.zeros_like(low))).all()
    with pytest.raises(ValueError):
        pool_fine(fine, 6, 6)


def test_fixed_control_needs_no_feedback_and_rotating_preserves_mass():
    from experiments.feedback.scale_study import fusion

    low, high = torch.zeros(6, 4), torch.ones(6, 4)
    gate = torch.linspace(0, 1, 6)[:, None]
    fixed = fusion(low, high, None, "fixed", 0.5)
    torch.testing.assert_close(fixed, high * 0.20)
    for k, g in [("guided", gate), ("mean", gate.mean()), ("rotated", gate.flip(0))]:
        assert torch.equal(fusion(low, high, gate, k, 0), low)
        torch.testing.assert_close(fusion(low, high, gate, k, 1.0), high * g)
    with pytest.raises(ValueError):
        fusion(low, high, None, "guided", 1.0)


def test_scale_screen_uses_common_strength():
    from experiments.feedback.statistics_gqa import select_strength

    values = {"fixed_half": 0.42, "fixed_full": 0.51, "guided_half": 0.49, "guided_full": 0.44}
    assert select_strength(values) == "half"
    values["fixed_full"] = 0.45
    assert select_strength(values) == "full"
    with pytest.raises(ValueError):
        select_strength({"fixed_full": 0.5})


def test_auc_fractional_weights_and_ties():
    from experiments.feedback.readout_stats import soft_auc

    y = [0.2, 0.5, 0.7, 1, 0]
    x = [1, 2, 2, 5, 1]
    pairs = [
        (y[i] * (1 - y[j]), int(a > b) + 0.5 * int(a == b)) for i, a in enumerate(x) for j, b in enumerate(x)
    ]
    expected = sum(w * c for w, c in pairs) / sum(w for w, _ in pairs)
    assert soft_auc(x, y) == pytest.approx(expected)
    assert soft_auc([1] * 5, y) == pytest.approx(0.5)
    assert soft_auc([0, 1], [0, 1]) == 1
    assert soft_auc([1, 0], [0, 1]) == 0
    with pytest.raises(ValueError):
        soft_auc([0, 1], [0, 0])


def test_readout_fits_image_weighted_solution():
    from experiments.feedback.readout import Ridge, centered

    probe = Ridge()
    rows, targets = [], []
    for n in [3, 6, 9]:
        x = centered(torch.arange(n * 3).reshape(n, 3))
        y = torch.linspace(0, 1, n, dtype=torch.float64)
        probe.add(x, y)
        rows.append(x / n**0.5)
        targets.append((y - y.mean()) / n**0.5)
    rows = torch.cat(rows + [torch.eye(3, dtype=torch.float64) * 0.1**0.5])
    targets = torch.cat(targets + [rows.new_zeros(3)])
    torch.testing.assert_close(probe.fit(), torch.linalg.lstsq(rows, targets).solution)
    assert not centered(torch.ones(8, 3)).count_nonzero()


def test_readout_fitting_uses_other_training_images():
    from experiments.feedback.readout import training_subset

    rows = [{"image_id": i, "source_split": "train", "boxes": [1]} for i in [4, 5, 5, 8, 7, 4, 7, 3, 0]]
    rows[3]["boxes"] = []
    assert [r["image_id"] for r in training_subset(rows, 2, 2)] == [7, 3]
    with pytest.raises(ValueError):
        training_subset(rows, 2, 4)
    rows[-2]["source_split"] = "val"
    with pytest.raises(ValueError):
        training_subset(rows, 2, 2)


def test_exit_gate_conserves_image_norm_and_can_be_bypassed():
    from experiments.feedback.exit_study import redistribute

    first = torch.zeros(8, 3)
    second = torch.ones_like(first)
    gates = torch.arange(8, dtype=torch.float32).reshape(-1, 1) / 8
    actual = redistribute(first, second, gates)
    assert torch.all(torch.diff(actual[:, 0]) > 0)
    torch.testing.assert_close((actual - first).norm(), (second - first).norm())
    assert torch.equal(redistribute(first, second, torch.full_like(gates, 0.76)), second)
    assert torch.equal(redistribute(first, first, gates), first)
    with pytest.raises(ValueError):
        redistribute(first, second, gates.flatten())


def test_exit_study_requires_improving_both_metrics_against_all_three():
    from experiments.feedback.exit_stats import ADDED, REFERENCES, exit_summary

    row = {"image_id": "A", "question_id": "1"}
    for key in (*ADDED, *REFERENCES):
        row[key + "_correct"] = int(key == "guided")
        row[key + "_nll"] = 0.3 if key == "guided" else 0.4
    assert exit_summary([row])["qualifies"]
    assert not exit_summary([{**row, "matched_nll": 0.3}])["qualifies"]
    assert not exit_summary([{**row, "loop_correct": 1}])["qualifies"]
