from __future__ import annotations

import torch
import torch.nn.functional as F


def symmetric_info_nce(a: torch.Tensor, b: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    if len(a) < 2:
        return a.new_tensor(0.0)
    logits = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T / temperature
    targets = torch.arange(len(a), device=a.device)
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))


def normalized_variance_regularizer(*embeddings: torch.Tensor) -> torch.Tensor:
    """Discourage collapsed dimensions in L2-normalized embedding spaces."""
    penalties = []
    for embedding in embeddings:
        target_std = embedding.shape[-1] ** -0.5
        std = torch.sqrt(embedding.var(dim=0, unbiased=False) + 1e-4)
        penalties.append(F.relu(target_std - std).mean())
    return torch.stack(penalties).mean()


def training_objective(
    z_time: torch.Tensor,
    z_visual: torch.Tensor,
    z_augmented: torch.Tensor,
    z_fused: torch.Tensor,
    config: dict,
    z_fused_augmented: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    temperature = float(config.get("temperature", 0.1))
    cross = symmetric_info_nce(z_time, z_visual, temperature)
    temporal = symmetric_info_nce(z_time, z_augmented, temperature)
    fusion_objective = str(config.get("fusion_objective", "alignment"))
    if fusion_objective == "fused_temporal":
        if z_fused_augmented is None:
            raise ValueError("fused_temporal requires z_fused_augmented")
        fusion = symmetric_info_nce(z_fused, z_fused_augmented, temperature)
    elif fusion_objective == "alignment":
        fusion = 1.0 - 0.5 * (
            F.cosine_similarity(z_fused, z_time, dim=-1).mean()
            + F.cosine_similarity(z_fused, z_visual, dim=-1).mean()
        )
    else:
        raise ValueError(f"Unsupported fusion objective: {fusion_objective}")
    variance = normalized_variance_regularizer(z_time, z_visual, z_fused)
    total = (
        float(config.get("lambda_cross_modal", 1.0)) * cross
        + float(config.get("lambda_temporal", 0.5)) * temporal
        + float(config.get("lambda_fusion", 0.25)) * fusion
        + float(config.get("lambda_variance", 0.0)) * variance
    )
    values = {
        "total": float(total.detach()),
        "cross_modal": float(cross.detach()),
        "temporal": float(temporal.detach()),
        "fusion": float(fusion.detach()),
        "variance": float(variance.detach()),
    }
    return total, values
