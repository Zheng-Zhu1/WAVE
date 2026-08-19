from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class SinusoidalPositionEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 10000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_len, dim)
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > self.pe.shape[1]:
            raise ValueError(f"Sequence length {x.shape[1]} exceeds positional limit")
        return x + self.pe[:, : x.shape[1]]


class AttentionPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.score(x), dim=1)
        return (weights * x).sum(dim=1)


class ConvBlock(nn.Module):
    """Conv1d → BN → GELU with residual connection."""
    def __init__(self, in_ch: int, out_ch: int, kernel: int):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, padding=kernel // 2)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.GELU()
        self.residual = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x))) + self.residual(x)


class TemporalEncoder(nn.Module):
    """Multi-scale local morphology + long-range temporal context."""

    def __init__(
        self,
        input_channels: int,
        hidden_dim: int = 128,
        conv_kernels: list[int] | tuple[int, ...] = (3, 5, 7, 11, 21),
        transformer_layers: int = 4,
        attention_heads: int = 4,
        max_tokens: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        if not conv_kernels or any(kernel <= 0 or kernel % 2 == 0 for kernel in conv_kernels):
            raise ValueError("conv_kernels must contain positive odd integers")
        if hidden_dim % attention_heads != 0:
            raise ValueError("hidden_dim must be divisible by attention_heads")
        branch_dim = max(16, hidden_dim // len(conv_kernels))
        self.branches = nn.ModuleList(
            [ConvBlock(input_channels, branch_dim, k) for k in conv_kernels]
        )
        merged_dim = branch_dim * len(conv_kernels)
        self.merge = nn.Sequential(
            nn.Conv1d(merged_dim, hidden_dim, 1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        self.max_tokens = max_tokens
        self.position = SinusoidalPositionEncoding(hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=attention_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, transformer_layers)
        self.norm = nn.LayerNorm(hidden_dim)
        self.attn_pool = AttentionPool(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # input is (B,T,C); convolutions expect (B,C,T)
        x = x.transpose(1, 2)
        x = torch.cat([branch(x) for branch in self.branches], dim=1)
        x = self.merge(x)
        if x.shape[-1] > self.max_tokens:
            x = F.adaptive_avg_pool1d(x, self.max_tokens)
        x = x.transpose(1, 2)
        x = self.position(x)
        x = self.transformer(x)
        x = self.norm(x)
        # Combine attention pooling and max pooling
        pooled = self.attn_pool(x)
        max_pooled = x.max(dim=1).values
        return pooled + max_pooled


class ProjectionHead(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_multiplier: int = 2, dropout: float = 0.1):
        super().__init__()
        hidden = input_dim * hidden_multiplier
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, input_dim),
            nn.GELU(),
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class GatedFusion(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1, mode: str = "learned"):
        super().__init__()
        if mode not in {"learned", "equal_average", "interaction_residual"}:
            raise ValueError(f"Unsupported fusion mode: {mode}")
        self.mode = mode
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )
        self.refine = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.Dropout(dropout),
        )
        # Start from the safe gated average and let training add refinement only
        # when the objective provides evidence that it is useful.
        initial_scale = 0.1 if mode == "interaction_residual" else 0.0
        self.refine_scale = nn.Parameter(torch.tensor(initial_scale))
        if mode == "interaction_residual":
            self.interaction_refine = nn.Sequential(
                nn.Linear(dim * 4, dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim, dim),
                nn.LayerNorm(dim),
            )
            # These legacy branches stay in the state dict for compatibility but
            # are not optimized by the interaction-residual variant.
            for parameter in self.gate.parameters():
                parameter.requires_grad = False
            for parameter in self.refine.parameters():
                parameter.requires_grad = False

    def forward_with_components(self, time: torch.Tensor, visual: torch.Tensor):
        if self.mode in {"equal_average", "interaction_residual"}:
            gate = torch.full(
                (len(time), 1), 0.5, dtype=time.dtype, device=time.device
            )
            average = F.normalize(time + visual, dim=-1)
            if self.mode == "interaction_residual":
                interaction = torch.cat(
                    [time, visual, torch.abs(time - visual), time * visual], dim=-1
                )
                # LayerNorm gives this vector an L2 norm close to sqrt(dim).
                # Normalize it so refine_scale is the actual residual-to-base
                # magnitude ratio instead of an embedding-dimension-dependent one.
                residual = F.normalize(self.interaction_refine(interaction), dim=-1)
                fused = F.normalize(average + self.refine_scale * residual, dim=-1)
                return fused, gate, average
            return average, gate, average
        gate = torch.sigmoid(self.gate(torch.cat([time, visual], dim=-1)))
        pre_refine = F.normalize(gate * time + (1.0 - gate) * visual, dim=-1)
        residual = self.refine(pre_refine)
        fused = F.normalize(pre_refine + self.refine_scale * residual, dim=-1)
        return fused, gate, pre_refine

    def forward(self, time: torch.Tensor, visual: torch.Tensor):
        fused, gate, _ = self.forward_with_components(time, visual)
        return fused, gate


class SeeMTS(nn.Module):
    def __init__(self, input_channels: int, config: dict):
        super().__init__()
        try:
            import open_clip
        except ImportError as exc:
            raise ImportError("Install open_clip_torch before creating SeeMTS.") from exc

        temporal_cfg = config["temporal"]
        clip_cfg = config["clip"]
        self.temporal = TemporalEncoder(input_channels=input_channels, **temporal_cfg)
        self.clip, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            clip_cfg["model_name"], pretrained=clip_cfg["pretrained"]
        )
        self.clip_trainable = bool(clip_cfg.get("trainable", False))
        for parameter in self.clip.parameters():
            parameter.requires_grad = self.clip_trainable

        clip_dim = int(getattr(self.clip.visual, "output_dim"))
        hidden_dim = int(temporal_cfg["hidden_dim"])
        embedding_dim = int(config["embedding_dim"])
        dropout = float(config.get("dropout", 0.1))
        self.time_projector = ProjectionHead(hidden_dim, embedding_dim, dropout=dropout)
        self.visual_projector = ProjectionHead(clip_dim, embedding_dim, dropout=dropout)
        self.fusion = GatedFusion(
            embedding_dim,
            dropout=dropout,
            mode=str(config.get("fusion_mode", "learned")),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.clip_trainable:
            self.clip.eval()
        return self

    def encode_time(self, x: torch.Tensor) -> torch.Tensor:
        return self.time_projector(self.temporal(x))

    def encode_visual(self, image: torch.Tensor) -> torch.Tensor:
        context = torch.enable_grad() if self.clip_trainable else torch.no_grad()
        with context:
            features = self.clip.encode_image(image)
        return self.visual_projector(features.float())

    def forward(self, x: torch.Tensor, image: torch.Tensor):
        z_time = self.encode_time(x)
        z_visual = self.encode_visual(image)
        z_fused, gate, z_gated = self.fusion.forward_with_components(z_time, z_visual)
        return {
            "time": z_time,
            "visual": z_visual,
            "gated_pre_refine": z_gated,
            "fused": z_fused,
            "gate": gate,
        }
