import numpy as np
import pytest
import torch

import seemts.data as data_module
from seemts.data import normalize_mts, temporal_augment
from seemts.explain import (
    aggregate_evidence_curves,
    aggregate_cluster_segments,
    align_cluster_labels,
    cluster_margin,
    interval_iou,
    make_multiscale_windows,
    mask_segment,
)
from seemts.metrics import (
    cluster_embeddings,
    clustering_accuracy,
    find_cluster_representatives,
    gate_diagnostics,
)
from seemts.losses import training_objective
from seemts.models import GatedFusion
from seemts.waveform import WaveformRenderer


def test_normalize_per_channel():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(8, 20, 3)).astype(np.float32)
    normalized = normalize_mts(x, "per_channel")
    assert np.allclose(normalized.mean(axis=(0, 1)), 0, atol=1e-5)
    assert np.allclose(normalized.std(axis=(0, 1)), 1, atol=1e-5)


def test_clustering_accuracy_is_permutation_invariant():
    true = np.array([0, 0, 1, 1, 2, 2])
    predicted = np.array([2, 2, 0, 0, 1, 1])
    assert clustering_accuracy(true, predicted) == 1.0


def test_gated_fusion_starts_as_safe_pre_refine_average():
    torch.manual_seed(0)
    fusion = GatedFusion(dim=8, dropout=0.0).eval()
    time = torch.nn.functional.normalize(torch.randn(5, 8), dim=-1)
    visual = torch.nn.functional.normalize(torch.randn(5, 8), dim=-1)
    fused, gate, pre_refine = fusion.forward_with_components(time, visual)
    assert gate.shape == (5, 1)
    assert torch.allclose(fused, pre_refine, atol=1e-7)
    assert fusion.refine_scale.item() == 0.0


def test_equal_average_fusion_is_exact_and_input_independent():
    torch.manual_seed(0)
    fusion = GatedFusion(dim=8, dropout=0.0, mode="equal_average").eval()
    time = torch.nn.functional.normalize(torch.randn(5, 8), dim=-1)
    visual = torch.nn.functional.normalize(torch.randn(5, 8), dim=-1)
    fused, gate, pre_refine = fusion.forward_with_components(time, visual)
    expected = torch.nn.functional.normalize(time + visual, dim=-1)
    assert torch.allclose(fused, expected, atol=1e-7)
    assert torch.allclose(pre_refine, expected, atol=1e-7)
    assert torch.all(gate == 0.5)


def test_interaction_residual_is_active_and_has_gradients():
    torch.manual_seed(0)
    fusion = GatedFusion(dim=8, dropout=0.0, mode="interaction_residual")
    time = torch.nn.functional.normalize(torch.randn(6, 8), dim=-1)
    visual = torch.nn.functional.normalize(torch.randn(6, 8), dim=-1)
    augmented = torch.nn.functional.normalize(time + 0.1 * torch.randn(6, 8), dim=-1)
    fused, gate, average = fusion.forward_with_components(time, visual)
    fused_augmented, _ = fusion(augmented, visual)
    loss, _ = training_objective(
        time,
        visual,
        augmented,
        fused,
        {
            "fusion_objective": "fused_temporal",
            "lambda_cross_modal": 0.0,
            "lambda_temporal": 0.0,
            "lambda_fusion": 1.0,
        },
        z_fused_augmented=fused_augmented,
    )
    loss.backward()
    assert fusion.refine_scale.item() == pytest.approx(0.1)
    assert not torch.allclose(fused, average)
    assert torch.all(gate == 0.5)
    assert fusion.refine_scale.grad is not None
    assert fusion.refine_scale.grad.abs().item() > 0
    gradients = [p.grad for p in fusion.interaction_refine.parameters() if p.requires_grad]
    assert gradients and sum(g.abs().sum().item() for g in gradients if g is not None) > 0


def test_fused_temporal_objective_requires_augmented_fusion():
    z = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    with pytest.raises(ValueError, match="z_fused_augmented"):
        training_objective(z, z, z, z, {"fusion_objective": "fused_temporal"})


def test_renderer_output_size(tmp_path):
    t = np.linspace(0, 2 * np.pi, 50)
    x = np.stack([np.sin(t), np.cos(t)], axis=-1)[None].astype(np.float32)
    renderer = WaveformRenderer(
        {"width": 96, "height": 64, "cache_dir": str(tmp_path)}, "toy", x
    )
    image = renderer.render(x[0])
    assert image.size == (96, 64)
    assert image.mode == "RGB"


def test_renderer_cache_changes_with_data_and_background(tmp_path):
    x = np.zeros((2, 20, 1), dtype=np.float32)
    config = {"cache_dir": str(tmp_path), "background": "white"}
    first = WaveformRenderer(config, "toy", x)
    changed_data = WaveformRenderer(config, "toy", x + 1)
    changed_background = WaveformRenderer({**config, "background": "black"}, "toy", x)
    assert first.cache != changed_data.cache
    assert first.cache != changed_background.cache


def test_temporal_warp_preserves_prior_augmentations(monkeypatch):
    monkeypatch.setattr(data_module, "_interp1d", lambda x_new, x, y: y)
    torch.manual_seed(0)
    x = torch.ones(1, 20, 1)
    augmented = temporal_augment(x)
    # Time masking changes at most one element for this shape. The remaining
    # differences therefore demonstrate that scaling/jitter survived warping.
    assert int(((augmented - x).abs() > 1e-5).sum()) > 1


def test_cluster_details_and_representatives_share_coordinate_space(monkeypatch):
    # Some Windows Anaconda builds expose an incomplete OpenBLAS config through
    # threadpoolctl. This probe is unrelated to K-means correctness.
    from sklearn.cluster import KMeans
    import sklearn.cluster._kmeans as kmeans_module
    from contextlib import nullcontext
    monkeypatch.setattr(KMeans, "_check_mkl_vcomp", lambda *args, **kwargs: None)
    if hasattr(kmeans_module, "threadpool_limits"):
        monkeypatch.setattr(kmeans_module, "threadpool_limits", lambda *args, **kwargs: nullcontext())
    embeddings = np.array([[0.0, 0.0], [0.1, 0.0], [10.0, 5.0], [10.1, 5.0]])
    prediction, _, centroids, scaled, scaler = cluster_embeddings(
        embeddings, n_clusters=2, seed=0, return_details=True
    )
    representatives = find_cluster_representatives(scaled, prediction, centroids)
    assert len(representatives) == 2
    assert scaler.mean_.shape == (2,)
    for representative in representatives:
        cluster = representative["cluster"]
        members = np.where(prediction == cluster)[0]
        expected = members[np.argmin(np.linalg.norm(scaled[members] - centroids[cluster], axis=1))]
        assert representative["index"] == expected


def test_explanation_window_and_margin_helpers():
    windows = make_multiscale_windows(20, fractions=(0.2,), stride_ratio=0.5)
    assert (16, 20) in windows
    sample = np.arange(20, dtype=np.float32)[:, None]
    masked = mask_segment(sample, 4, 8)
    assert np.allclose(masked[4:8, 0], np.arange(4, 8))
    centroids = np.array([[0.0, 0.0], [3.0, 0.0]])
    assert cluster_margin(np.array([0.5, 0.0]), 0, centroids) > 0

    entries = [
        {"start": 0, "end": 4, "start_fraction": 0.0, "end_fraction": 0.2,
         "score": 1.0, "paired_margin_drop": 2.0, "numeric_margin_drop": 1.0,
         "visual_margin_drop": 1.0, "alignment_drop": 0.1},
        {"start": 0, "end": 4, "start_fraction": 0.0, "end_fraction": 0.2,
         "score": 0.5, "paired_margin_drop": 1.0, "numeric_margin_drop": 0.5,
         "visual_margin_drop": 0.5, "alignment_drop": 0.0},
    ]
    selected = aggregate_cluster_segments(entries, sample_count=2, top_k=1)
    assert selected[0]["support"] == 1.0
    assert selected[0]["cross_modal_support"] == 1.0
    assert selected[0]["evidence_type"] == "cross_modal"


def test_cross_modal_label_requires_majority_support():
    entries = []
    for index in range(5):
        entries.append(
            {
                "start": 0,
                "end": 4,
                "start_fraction": 0.0,
                "end_fraction": 0.2,
                "score": 1.0,
                "paired_margin_drop": 1.0,
                "numeric_margin_drop": 5.0 if index == 0 else -0.1,
                "visual_margin_drop": 1.0,
                "alignment_drop": 0.1,
            }
        )
    selected = aggregate_cluster_segments(
        entries, sample_count=5, top_k=1, cross_modal_threshold=0.6
    )
    assert selected[0]["cross_modal_support"] == 0.2
    assert selected[0]["evidence_type"] == "mixed"


def test_nonpositive_explanation_windows_are_not_selected():
    entry = {
        "start": 0,
        "end": 4,
        "start_fraction": 0.0,
        "end_fraction": 0.2,
        "score": -1.0,
        "paired_margin_drop": -1.0,
        "numeric_margin_drop": -1.0,
        "visual_margin_drop": -1.0,
        "alignment_drop": 0.0,
    }
    assert aggregate_cluster_segments([entry], sample_count=1, top_k=1) == []


def test_alignment_alone_cannot_turn_counterevidence_into_top_segment():
    entry = {
        "start": 0,
        "end": 4,
        "start_fraction": 0.0,
        "end_fraction": 0.2,
        "score": 0.5,
        "paired_margin_drop": -1.0,
        "numeric_margin_drop": -1.0,
        "visual_margin_drop": -1.0,
        "alignment_drop": 10.0,
    }
    assert aggregate_cluster_segments([entry], sample_count=1, top_k=1) == []


def test_evidence_curves_average_windows_within_sample_first():
    entries = [
        {
            "sample_index": 0, "start": 0, "end": 2, "score": 2.0,
            "paired_margin_drop": 4.0, "numeric_margin_drop": 2.0,
            "visual_margin_drop": 2.0, "alignment_drop": 0.5,
        },
        {
            "sample_index": 0, "start": 1, "end": 3, "score": 4.0,
            "paired_margin_drop": 8.0, "numeric_margin_drop": 4.0,
            "visual_margin_drop": 4.0, "alignment_drop": 1.0,
        },
        {
            "sample_index": 1, "start": 0, "end": 3, "score": -2.0,
            "paired_margin_drop": -4.0, "numeric_margin_drop": -2.0,
            "visual_margin_drop": -2.0, "alignment_drop": -0.5,
        },
    ]
    curves = aggregate_evidence_curves(entries, sequence_length=3)
    # At t=1 sample 0 averages its two overlapping windows to 3; sample 1 is -2.
    assert curves["score"]["mean"][1] == pytest.approx(0.5)
    assert curves["score"]["positive_support"][1] == pytest.approx(0.5)
    assert curves["validated_score"]["mean"][1] == pytest.approx(1.5)
    assert len(curves["visual_margin_drop"]["normalized"]) == 3


def test_variance_regularizer_is_finite_for_singleton_batch():
    z = torch.nn.functional.normalize(torch.ones(1, 8), dim=-1)
    loss, values = training_objective(
        z, z, z, z, {"lambda_variance": 0.03}
    )
    assert torch.isfinite(loss)
    assert np.isfinite(values["variance"])


def test_cross_seed_cluster_and_interval_alignment():
    mapping, contingency = align_cluster_labels(
        np.array([0, 0, 1, 1]), np.array([1, 1, 0, 0])
    )
    assert mapping == {0: 1, 1: 0}
    assert contingency[0, 1] == 2
    left = {"start_fraction": 0.2, "end_fraction": 0.5}
    right = {"start_fraction": 0.3, "end_fraction": 0.6}
    assert np.isclose(interval_iou(left, right), 0.5)


def test_gate_collapse_diagnostic():
    collapsed = gate_diagnostics(np.array([0.499, 0.5, 0.501]))
    adaptive = gate_diagnostics(np.array([0.2, 0.5, 0.8]))
    assert collapsed["collapsed"] is True
    assert adaptive["collapsed"] is False
