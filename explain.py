from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment


def make_multiscale_windows(
    length: int,
    fractions: tuple[float, ...] = (0.05, 0.1, 0.2),
    stride_ratio: float = 0.5,
) -> list[tuple[int, int]]:
    """Create deterministic windows, always including a window ending at ``length``."""
    windows: set[tuple[int, int]] = set()
    for fraction in fractions:
        width = min(length, max(2, int(round(length * fraction))))
        stride = max(1, int(round(width * stride_ratio)))
        starts = list(range(0, max(length - width + 1, 1), stride))
        starts.append(max(0, length - width))
        windows.update((start, min(length, start + width)) for start in starts)
    return sorted(windows, key=lambda item: (item[1] - item[0], item[0]))


def mask_segment(sample: np.ndarray, start: int, end: int) -> np.ndarray:
    """Replace a segment with a boundary-preserving linear counterfactual."""
    masked = np.array(sample, copy=True)
    length = len(masked)
    if not 0 <= start < end <= length:
        raise ValueError(f"Invalid segment [{start}, {end}) for length {length}")
    if start == 0 and end == length:
        masked[:] = 0.0
    elif start == 0:
        masked[start:end] = masked[end]
    elif end == length:
        masked[start:end] = masked[start - 1]
    else:
        weights = np.linspace(0.0, 1.0, end - start + 2, dtype=np.float32)[1:-1, None]
        left = masked[start - 1][None, :]
        right = masked[end][None, :]
        masked[start:end] = left * (1.0 - weights) + right * weights
    return masked


def mask_segments(sample: np.ndarray, segments: list[dict]) -> np.ndarray:
    """Apply several temporal counterfactual masks to the same sample."""
    masked = np.array(sample, copy=True)
    for segment in sorted(segments, key=lambda item: (item["start"], item["end"])):
        masked = mask_segment(masked, int(segment["start"]), int(segment["end"]))
    return masked


def mask_waveform_image(
    image: Image.Image,
    start: int,
    end: int,
    sequence_length: int,
    background: str = "white",
    margin: int = 5,
) -> Image.Image:
    """Remove the image stripe corresponding to a temporal segment."""
    masked = image.copy().convert("RGB")
    usable = max(masked.width - 2 * margin - 1, 1)
    denominator = max(sequence_length - 1, 1)
    x0 = margin + int(round(start / denominator * usable))
    x1 = margin + int(round(max(start, end - 1) / denominator * usable))
    ImageDraw.Draw(masked).rectangle((x0, 0, max(x0, x1), masked.height - 1), fill=background)
    return masked


def cluster_margin(scaled_embedding: np.ndarray, cluster: int, centroids: np.ndarray) -> float:
    """Positive values mean the embedding is closer to its cluster than any rival."""
    distances = np.sum((centroids - scaled_embedding[None, :]) ** 2, axis=1)
    own = float(distances[cluster])
    rivals = np.delete(distances, cluster)
    return float(rivals.min() - own) if len(rivals) else 0.0


def _scale(embedding: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (embedding - mean) / np.maximum(scale, 1e-12)


@torch.no_grad()
def explain_sample_windows(
    model,
    renderer,
    sample: np.ndarray,
    sample_index: int,
    cluster: int,
    centroids: np.ndarray,
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    windows: list[tuple[int, int]],
    device: torch.device,
    batch_size: int = 64,
) -> tuple[list[dict], dict]:
    """Score paired numerical/image occlusions against a fixed K-means solution."""
    model.eval()
    base_pil = renderer.render(sample)
    base_image = renderer.preprocess(base_pil).unsqueeze(0).to(device)
    base_x = torch.from_numpy(sample).float().unsqueeze(0).to(device)
    z_time = model.encode_time(base_x)
    z_visual = model.encode_visual(base_image)
    z_fused, gate = model.fusion(z_time, z_visual)

    base_scaled = _scale(z_fused.cpu().numpy()[0], scaler_mean, scaler_scale)
    base_margin = cluster_margin(base_scaled, cluster, centroids)
    base_alignment = float(F.cosine_similarity(z_time, z_visual).item())
    nearest = int(np.argmin(np.sum((centroids - base_scaled[None, :]) ** 2, axis=1)))

    results: list[dict] = []
    for offset in range(0, len(windows), batch_size):
        batch_windows = windows[offset : offset + batch_size]
        masked_arrays = [mask_segment(sample, start, end) for start, end in batch_windows]
        masked_x = torch.from_numpy(np.stack(masked_arrays)).float().to(device)
        # Re-render the numerical counterfactual for the visual branch. This keeps
        # paired occlusions semantically identical and avoids an artificial blank
        # stripe that a vision encoder could treat as an out-of-distribution cue.
        masked_images = torch.stack(
            [renderer.preprocess(renderer.render(masked)) for masked in masked_arrays]
        ).to(device)

        time_masked = model.encode_time(masked_x)
        visual_masked = model.encode_visual(masked_images)
        expanded_time = z_time.expand(len(batch_windows), -1)
        expanded_visual = z_visual.expand(len(batch_windows), -1)
        numeric_fused, _ = model.fusion(time_masked, expanded_visual)
        visual_fused, _ = model.fusion(expanded_time, visual_masked)
        paired_fused, _ = model.fusion(time_masked, visual_masked)

        numeric_scaled = _scale(numeric_fused.cpu().numpy(), scaler_mean, scaler_scale)
        visual_scaled = _scale(visual_fused.cpu().numpy(), scaler_mean, scaler_scale)
        paired_scaled = _scale(paired_fused.cpu().numpy(), scaler_mean, scaler_scale)
        paired_alignment = F.cosine_similarity(time_masked, visual_masked).cpu().numpy()

        for row, (start, end) in enumerate(batch_windows):
            numeric_drop = base_margin - cluster_margin(numeric_scaled[row], cluster, centroids)
            visual_drop = base_margin - cluster_margin(visual_scaled[row], cluster, centroids)
            paired_drop = base_margin - cluster_margin(paired_scaled[row], cluster, centroids)
            alignment_drop = base_alignment - float(paired_alignment[row])
            denominator = max(abs(base_margin), 1.0)
            score = (
                paired_drop / denominator
                + 0.25 * numeric_drop / denominator
                + 0.25 * visual_drop / denominator
                + 0.5 * max(alignment_drop, 0.0)
            )
            results.append(
                {
                    "sample_index": int(sample_index),
                    "start": int(start),
                    "end": int(end),
                    "start_fraction": float(start / len(sample)),
                    "end_fraction": float(end / len(sample)),
                    "score": float(score),
                    "paired_margin_drop": float(paired_drop),
                    "numeric_margin_drop": float(numeric_drop),
                    "visual_margin_drop": float(visual_drop),
                    "alignment_drop": float(alignment_drop),
                }
            )

    metadata = {
        "sample_index": int(sample_index),
        "base_margin": float(base_margin),
        "base_alignment": float(base_alignment),
        "base_gate_time": float(gate.item()),
        "nearest_cluster": nearest,
        "assignment_matches": bool(nearest == cluster),
    }
    return results, metadata


def _overlap_ratio(a: dict, b: dict) -> float:
    intersection = max(0.0, min(a["end_fraction"], b["end_fraction"]) - max(a["start_fraction"], b["start_fraction"]))
    shorter = min(a["end_fraction"] - a["start_fraction"], b["end_fraction"] - b["start_fraction"])
    return intersection / max(shorter, 1e-12)


def aggregate_cluster_segments(
    scored_windows: list[dict],
    sample_count: int,
    top_k: int = 3,
    max_overlap: float = 0.5,
    cross_modal_threshold: float = 0.6,
) -> list[dict]:
    grouped: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for entry in scored_windows:
        grouped[(entry["start"], entry["end"])].append(entry)

    candidates = []
    for (start, end), entries in grouped.items():
        mean_score = float(np.mean([item["score"] for item in entries]))
        support = float(sum(item["score"] > 0 for item in entries) / max(sample_count, 1))
        cross_modal_support = float(
            sum(item["numeric_margin_drop"] > 0 and item["visual_margin_drop"] > 0 for item in entries)
            / max(sample_count, 1)
        )
        numeric_mean = float(np.mean([item["numeric_margin_drop"] for item in entries]))
        visual_mean = float(np.mean([item["visual_margin_drop"] for item in entries]))
        paired_mean = float(np.mean([item["paired_margin_drop"] for item in entries]))
        if (
            numeric_mean > 0
            and visual_mean > 0
            and cross_modal_support >= cross_modal_threshold
        ):
            evidence_type = "cross_modal"
        elif numeric_mean > 0 and visual_mean > 0:
            evidence_type = "mixed"
        elif visual_mean > 0:
            evidence_type = "clip_dominant"
        elif numeric_mean > 0:
            evidence_type = "temporal_dominant"
        else:
            evidence_type = "counterevidence"
        candidate = {
            "start": int(start),
            "end": int(end),
            "start_fraction": float(np.mean([item["start_fraction"] for item in entries])),
            "end_fraction": float(np.mean([item["end_fraction"] for item in entries])),
            "mean_score": mean_score,
            "support": support,
            "cross_modal_support": cross_modal_support,
            "cross_modal_threshold": float(cross_modal_threshold),
            "evidence_type": evidence_type,
            "rank_score": float(
                mean_score
                * (0.5 + 0.5 * support)
                * (0.75 + 0.25 * cross_modal_support)
            ),
            "paired_margin_drop": paired_mean,
            "numeric_margin_drop": numeric_mean,
            "visual_margin_drop": visual_mean,
            "alignment_drop": float(np.mean([item["alignment_drop"] for item in entries])),
        }
        candidates.append(candidate)

    selected: list[dict] = []
    for candidate in sorted(candidates, key=lambda item: item["rank_score"], reverse=True):
        # Alignment loss can make the composite score positive even when the
        # paired counterfactual strengthens the cluster. Such a window is not
        # positive cluster evidence and must never be presented as Top-K.
        if (
            candidate["mean_score"] <= 0
            or candidate["rank_score"] <= 0
            or candidate["paired_margin_drop"] <= 0
        ):
            continue
        if all(_overlap_ratio(candidate, previous) <= max_overlap for previous in selected):
            selected.append(candidate)
        if len(selected) == top_k:
            break
    return selected


def aggregate_evidence_curves(
    scored_windows: list[dict],
    sequence_length: int,
) -> dict[str, dict[str, list[float] | float]]:
    """Turn overlapping multi-scale window scores into continuous time evidence.

    Window values are first averaged at every time point within each sample and
    are only then averaged across samples. This prevents samples with duplicate
    or missing windows from receiving disproportionate weight.
    """
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    if not scored_windows:
        raise ValueError("scored_windows must not be empty")
    metrics = (
        "validated_score",
        "score",
        "paired_margin_drop",
        "numeric_margin_drop",
        "visual_margin_drop",
        "alignment_drop",
    )
    by_sample: dict[int, list[dict]] = defaultdict(list)
    for entry in scored_windows:
        by_sample[int(entry["sample_index"])].append(entry)

    payload: dict[str, dict[str, list[float] | float]] = {}
    for metric in metrics:
        sample_curves = []
        for entries in by_sample.values():
            totals = np.zeros(sequence_length, dtype=np.float64)
            counts = np.zeros(sequence_length, dtype=np.float64)
            for entry in entries:
                start = max(0, int(entry["start"]))
                end = min(sequence_length, int(entry["end"]))
                if start >= end:
                    continue
                value = (
                    max(float(entry["score"]), 0.0)
                    if metric == "validated_score" and float(entry["paired_margin_drop"]) > 0
                    else 0.0
                    if metric == "validated_score"
                    else float(entry[metric])
                )
                totals[start:end] += value
                counts[start:end] += 1.0
            sample_curves.append(np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0))
        matrix = np.stack(sample_curves)
        mean = matrix.mean(axis=0)
        std = matrix.std(axis=0)
        positive_support = (matrix > 0).mean(axis=0)
        robust_scale = float(np.quantile(np.abs(mean), 0.95))
        if robust_scale < 1e-12:
            robust_scale = float(max(np.abs(mean).max(), 1.0))
        normalized = np.clip(mean / robust_scale, -1.0, 1.0)
        payload[metric] = {
            "mean": mean.tolist(),
            "std": std.tolist(),
            "positive_support": positive_support.tolist(),
            "normalized": normalized.tolist(),
            "robust_scale": robust_scale,
        }
    payload["metadata"] = {
        "sample_count": float(len(by_sample)),
        "sequence_length": float(sequence_length),
        "normalization_quantile": 0.95,
    }
    return payload


def render_evidence_quicklook(
    renderer,
    sample: np.ndarray,
    cluster: int,
    sample_index: int,
    segments: list[dict],
    curves: dict,
    output_path,
) -> None:
    """Render a paper-friendly waveform plus one positive-evidence strip."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    channels = renderer.channel_indices.tolist()
    length = len(sample)
    x_axis = np.arange(length)
    channel_count = len(channels)
    fig = plt.figure(figsize=(9, 9), constrained_layout=True)
    grid = fig.add_gridspec(2, 1, height_ratios=[max(3.0, 0.55 * channel_count), 0.32])
    waveform_ax = fig.add_subplot(grid[0])
    palette = plt.get_cmap("tab10")

    for row, channel in enumerate(channels):
        values = sample[:, channel].astype(np.float64)
        low, high = np.percentile(values, [1, 99])
        scaled = (
            np.full_like(values, 0.5)
            if high - low < 1e-8
            else np.clip((values - low) / (high - low), 0.0, 1.0)
        )
        waveform_ax.plot(
            x_axis,
            scaled + channel_count - row - 1,
            color=palette(row % 10),
            linewidth=1.7,
        )

    for segment in segments:
        start, end = int(segment["start"]), int(segment["end"])
        waveform_ax.add_patch(
            Rectangle(
                (start, 0.01),
                end - start,
                channel_count + 0.09,
                facecolor=(0.95, 0.55, 0.12, 0.08),
                edgecolor="0.2",
                linewidth=1.2,
                linestyle="--",
                zorder=0.5,
            )
        )
    waveform_ax.set_xlim(-0.5, max(length + 0.5, 1))
    waveform_ax.set_ylim(-0.05, channel_count + 0.16)
    waveform_ax.set_xticks([])
    waveform_ax.set_yticks([])
    waveform_ax.grid(axis="x", color="0.9", linewidth=0.65)
    for spine in waveform_ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
        spine.set_color("0.2")

    heat_ax = fig.add_subplot(grid[1], sharex=waveform_ax)
    importance = np.asarray(curves["validated_score"]["normalized"], dtype=float)[None, :]
    heat_ax.imshow(
        importance,
        aspect="auto",
        interpolation="nearest",
        cmap="YlOrRd",
        vmin=0.0,
        vmax=1.0,
        extent=(0, length, 0, 1),
    )
    heat_ax.set_xticks([])
    heat_ax.set_yticks([])
    for segment in segments:
        start, end = int(segment["start"]), int(segment["end"])
        heat_ax.add_patch(
            Rectangle(
                (start, 0.04),
                end - start,
                0.92,
                facecolor="none",
                edgecolor="0.2",
                linewidth=0.9,
                linestyle="--",
            )
        )

    # Avoid bbox_inches='tight': it changes the exported pixel aspect ratio.
    fig.savefig(output_path, dpi=180, facecolor="white")
    plt.close(fig)


def render_evidence_heatmap(
    renderer,
    sample: np.ndarray,
    cluster: int,
    sample_index: int,
    segments: list[dict],
    curves: dict,
    output_path,
    window_fractions: list[float] | tuple[float, ...],
) -> None:
    """Render channel waveforms above continuous, modality-separated evidence."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    channels = renderer.channel_indices.tolist()
    length = len(sample)
    x_axis = np.arange(length)
    channel_count = len(channels)
    figure_height = max(7.8, 5.3 + 0.42 * channel_count)
    fig = plt.figure(figsize=(14, figure_height), constrained_layout=True)
    grid = fig.add_gridspec(6, 1, height_ratios=[max(3.2, channel_count * 0.58), 0.34, 0.34, 0.34, 0.34, 0.18])
    waveform_ax = fig.add_subplot(grid[0])

    palette = plt.get_cmap("tab10")
    for row, channel in enumerate(channels):
        values = sample[:, channel].astype(np.float64)
        low, high = np.percentile(values, [1, 99])
        if high - low < 1e-8:
            scaled = np.full_like(values, 0.5)
        else:
            scaled = np.clip((values - low) / (high - low), 0.0, 1.0)
        offset = channel_count - row - 1
        waveform_ax.plot(x_axis, scaled + offset, color=palette(row % 10), linewidth=1.35)
    waveform_ax.set_yticks(np.arange(channel_count) + 0.5)
    waveform_ax.set_yticklabels([f"channel {channel}" for channel in reversed(channels)])
    waveform_ax.set_xlim(0, max(length - 1, 1))
    waveform_ax.set_ylim(-0.05, channel_count + 0.18)
    waveform_ax.set_ylabel("Normalized channel waveform")
    waveform_ax.grid(axis="x", color="0.9", linewidth=0.7)
    waveform_ax.tick_params(axis="x", labelbottom=False)
    waveform_ax.spines[["top", "right"]].set_visible(False)

    for rank, segment in enumerate(segments, start=1):
        start, end = int(segment["start"]), int(segment["end"])
        waveform_ax.axvspan(start, end, facecolor="none", edgecolor="0.15", linewidth=1.2, linestyle="--")
        waveform_ax.text(
            (start + end) / 2,
            channel_count + 0.05 - 0.18 * ((rank - 1) % 3),
            f"#{rank} [{start}, {end})",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.8},
        )
    if segments:
        evidence_summary = "\n".join(
            f"#{rank}: {segment['evidence_type'].replace('_', '-')} | "
            f"support {100 * float(segment['support']):.0f}%"
            for rank, segment in enumerate(segments, start=1)
        )
        waveform_ax.text(
            0.995,
            0.97,
            evidence_summary,
            transform=waveform_ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "0.65", "alpha": 0.9, "pad": 3},
        )
    else:
        waveform_ax.text(
            0.5,
            0.97,
            "No positive paired-evidence segment passed selection",
            transform=waveform_ax.transAxes,
            ha="center",
            va="top",
            fontsize=10,
            fontweight="bold",
            color="0.25",
            bbox={"facecolor": "white", "edgecolor": "0.5", "alpha": 0.9, "pad": 3},
        )

    row_specs = (
        ("score", "Selection score"),
        ("paired_margin_drop", "Paired re-render"),
        ("numeric_margin_drop", "Temporal only"),
        ("visual_margin_drop", "CLIP only"),
    )
    heat_axes = []
    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    image = None
    for grid_row, (metric, label) in enumerate(row_specs, start=1):
        axis = fig.add_subplot(grid[grid_row], sharex=waveform_ax)
        heat_axes.append(axis)
        normalized = np.asarray(curves[metric]["normalized"], dtype=float)[None, :]
        image = axis.imshow(
            normalized,
            aspect="auto",
            interpolation="nearest",
            cmap="RdBu_r",
            norm=norm,
            extent=(0, length, 0, 1),
        )
        raw_scale = float(curves[metric]["robust_scale"])
        axis.set_yticks([0.5])
        axis.set_yticklabels([f"{label}\np95 |raw|={raw_scale:.3g}"])
        axis.tick_params(axis="y", length=0, labelsize=9)
        axis.tick_params(axis="x", labelbottom=False)
        for rank, segment in enumerate(segments, start=1):
            midpoint = (int(segment["start"]) + int(segment["end"])) / 2
            axis.axvline(midpoint, color="0.15", linewidth=0.7, linestyle=":")
            if grid_row == 1:
                axis.text(midpoint, 0.5, str(rank), ha="center", va="center", fontsize=8, fontweight="bold")
        axis.spines[:].set_linewidth(0.6)

    heat_axes[-1].tick_params(axis="x", labelbottom=True)
    heat_axes[-1].set_xlabel("Time index")
    color_axis = fig.add_subplot(grid[5])
    color_axis.set_visible(False)
    colorbar = fig.colorbar(image, ax=heat_axes, orientation="horizontal", fraction=0.05, pad=0.08, aspect=45)
    colorbar.set_label("Robust-normalized evidence: red supports this cluster, blue opposes it")

    fraction_text = ", ".join(f"{100 * value:g}%" for value in window_fractions)
    sample_count = int(curves["metadata"]["sample_count"])
    fig.suptitle(
        f"Cluster {cluster} evidence map — medoid sample #{sample_index}\n"
        f"Counterfactual mask windows {fraction_text}; aggregate {sample_count} stratified cluster members\n"
        "score = margin-normalized paired drop + 0.25 temporal drop + 0.25 CLIP drop "
        "+ 0.5 positive alignment drop; "
        "dashed boxes = support-weighted non-overlapping Top-K",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _random_segment_set(
    sequence_length: int,
    segment_lengths: list[int],
    rng: np.random.Generator,
    max_overlap: float = 0.5,
) -> list[dict]:
    """Sample a length-matched, weakly overlapping random interval set."""
    selected: list[dict] = []
    for width in segment_lengths:
        width = min(sequence_length, max(1, int(width)))
        candidate = None
        for _ in range(100):
            start = int(rng.integers(0, max(sequence_length - width + 1, 1)))
            trial = {
                "start": start,
                "end": start + width,
                "start_fraction": float(start / sequence_length),
                "end_fraction": float((start + width) / sequence_length),
            }
            candidate = trial
            if all(_overlap_ratio(trial, previous) <= max_overlap for previous in selected):
                break
        selected.append(candidate)
    return selected


@torch.no_grad()
def _paired_cluster_margins(
    model,
    renderer,
    samples: list[np.ndarray],
    cluster: int,
    centroids: np.ndarray,
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    margins: list[float] = []
    nearest: list[int] = []
    for offset in range(0, len(samples), batch_size):
        batch = samples[offset : offset + batch_size]
        x = torch.from_numpy(np.stack(batch)).float().to(device)
        images = torch.stack(
            [renderer.preprocess(renderer.render(sample)) for sample in batch]
        ).to(device)
        fused, _ = model.fusion(model.encode_time(x), model.encode_visual(images))
        scaled = _scale(fused.cpu().numpy(), scaler_mean, scaler_scale)
        for embedding in scaled:
            margins.append(cluster_margin(embedding, cluster, centroids))
            nearest.append(int(np.argmin(np.sum((centroids - embedding[None, :]) ** 2, axis=1))))
    return np.asarray(margins), np.asarray(nearest)


@torch.no_grad()
def evaluate_cluster_faithfulness(
    model,
    renderer,
    samples: list[np.ndarray],
    sample_indices: list[int],
    cluster: int,
    centroids: np.ndarray,
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    segments: list[dict],
    device: torch.device,
    top_ks: tuple[int, ...] = (1, 3),
    random_repeats: int = 20,
    seed: int = 0,
    batch_size: int = 64,
) -> dict:
    """Compare top-ranked occlusions with length-matched random intervals."""
    model.eval()
    if not samples or not segments:
        return {"sample_count": len(samples), "results": []}
    base_margins, base_nearest = _paired_cluster_margins(
        model, renderer, samples, cluster, centroids, scaler_mean, scaler_scale, device, batch_size
    )
    rng = np.random.default_rng(seed)
    results = []
    for requested_k in top_ks:
        k = min(int(requested_k), len(segments))
        chosen = segments[:k]
        top_samples = [mask_segments(sample, chosen) for sample in samples]
        top_margins, top_nearest = _paired_cluster_margins(
            model, renderer, top_samples, cluster, centroids,
            scaler_mean, scaler_scale, device, batch_size,
        )
        top_drops = base_margins - top_margins
        random_sets = [
            _random_segment_set(
                len(samples[0]),
                [int(item["end"]) - int(item["start"]) for item in chosen],
                rng,
            )
            for _ in range(random_repeats)
        ]
        random_samples = [
            mask_segments(sample, interval_set)
            for interval_set in random_sets
            for sample in samples
        ]
        random_margins, random_nearest = _paired_cluster_margins(
            model, renderer, random_samples, cluster, centroids,
            scaler_mean, scaler_scale, device, batch_size,
        )
        random_margins = random_margins.reshape(random_repeats, len(samples))
        random_nearest = random_nearest.reshape(random_repeats, len(samples))
        random_drops = base_margins[None, :] - random_margins
        random_repeat_means = random_drops.mean(axis=1)
        top_mean = float(top_drops.mean())
        random_mean = float(random_drops.mean())
        p_value = float(
            (1 + np.sum(random_repeat_means >= top_mean)) / (random_repeats + 1)
        )
        results.append(
            {
                "top_k": k,
                "selected_intervals": [[int(s["start"]), int(s["end"])] for s in chosen],
                "top_mean_margin_drop": top_mean,
                "top_std_margin_drop": float(top_drops.std()),
                "top_flip_rate": float(np.mean(top_nearest != cluster)),
                "random_mean_margin_drop": random_mean,
                "random_std_margin_drop": float(random_drops.std()),
                "random_flip_rate": float(np.mean(random_nearest != cluster)),
                "margin_drop_advantage": float(top_mean - random_mean),
                "margin_drop_ratio": float(top_mean / max(abs(random_mean), 1e-12)),
                "randomization_p_value": p_value,
                "per_sample": [
                    {
                        "sample_index": int(index),
                        "base_margin": float(base_margins[row]),
                        "base_assignment_matches": bool(base_nearest[row] == cluster),
                        "top_margin_drop": float(top_drops[row]),
                        "top_flipped": bool(top_nearest[row] != cluster),
                        "random_mean_margin_drop": float(random_drops[:, row].mean()),
                    }
                    for row, index in enumerate(sample_indices)
                ],
                "random_repeat_mean_drops": random_repeat_means.tolist(),
                "random_interval_sets": [
                    [[int(s["start"]), int(s["end"])] for s in interval_set]
                    for interval_set in random_sets
                ],
            }
        )
    return {
        "method": "paired counterfactual re-rendering; top intervals versus length-matched random intervals",
        "sample_count": len(samples),
        "random_repeats": int(random_repeats),
        "seed": int(seed),
        "results": results,
    }


def render_highlighted_waveform(
    renderer,
    sample: np.ndarray,
    cluster: int,
    sample_index: int,
    segments: list[dict],
    scale: int = 3,
) -> Image.Image:
    image = renderer.render(sample).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    colors = [(245, 158, 11, 72), (236, 72, 153, 64), (14, 165, 233, 64)]
    usable = max(image.width - 11, 1)
    for rank, segment in enumerate(segments):
        x0 = 5 + int(round(segment["start_fraction"] * usable))
        x1 = 5 + int(round(segment["end_fraction"] * usable))
        draw.rectangle((x0, 0, max(x0 + 1, x1), image.height - 1), fill=colors[rank % len(colors)])
    composed = Image.alpha_composite(image, overlay).convert("RGB")
    composed = composed.resize((composed.width * scale, composed.height * scale), Image.Resampling.LANCZOS)
    banner_height = 42
    output = Image.new("RGB", (composed.width, composed.height + banner_height), "white")
    output.paste(composed, (0, banner_height))
    color_names = ("orange", "pink", "blue")
    rank_text = ", ".join(
        f"{color_names[index % len(color_names)]} #{index + 1}"
        for index in range(len(segments))
    )
    label = f"Cluster {cluster} | medoid #{sample_index} | evidence rank: {rank_text}"
    ImageDraw.Draw(output).text((10, 12), label, fill="black")
    return output


def align_cluster_labels(first: np.ndarray, second: np.ndarray) -> tuple[dict[int, int], np.ndarray]:
    """Align two arbitrary cluster labelings by maximum sample overlap."""
    first = np.asarray(first, dtype=int)
    second = np.asarray(second, dtype=int)
    if first.shape != second.shape:
        raise ValueError("Cluster predictions must have the same shape")
    k_first = int(first.max()) + 1
    k_second = int(second.max()) + 1
    contingency = np.zeros((k_first, k_second), dtype=np.int64)
    for left, right in zip(first, second):
        contingency[left, right] += 1
    rows, cols = linear_sum_assignment(-contingency)
    return {int(row): int(col) for row, col in zip(rows, cols)}, contingency


def interval_iou(first: dict, second: dict) -> float:
    intersection = max(
        0.0,
        min(first["end_fraction"], second["end_fraction"])
        - max(first["start_fraction"], second["start_fraction"]),
    )
    union = (
        max(first["end_fraction"], second["end_fraction"])
        - min(first["start_fraction"], second["start_fraction"])
    )
    return float(intersection / max(union, 1e-12))


def match_explanation_segments(first: list[dict], second: list[dict]) -> tuple[list[dict], float]:
    if not first or not second:
        return [], 0.0
    similarities = np.array(
        [[interval_iou(left, right) for right in second] for left in first], dtype=float
    )
    rows, cols = linear_sum_assignment(-similarities)
    matches = [
        {
            "first_rank": int(row + 1),
            "second_rank": int(col + 1),
            "iou": float(similarities[row, col]),
            "first_interval": [first[row]["start"], first[row]["end"]],
            "second_interval": [second[col]["start"], second[col]["end"]],
            "first_evidence_type": first[row]["evidence_type"],
            "second_evidence_type": second[col]["evidence_type"],
        }
        for row, col in zip(rows, cols)
    ]
    return matches, float(np.mean([match["iou"] for match in matches]))
