from __future__ import annotations

import copy
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import temporal_augment
from .losses import training_objective


class CosineWarmupScheduler:
    """Linear warmup followed by cosine decay to a minimum LR."""

    def __init__(self, optimizer, warmup_epochs: int, total_epochs: int, min_lr_ratio: float = 0.01):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr_ratio = min_lr_ratio
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]

    def step(self, epoch: int):
        if epoch <= self.warmup_epochs:
            scale = epoch / max(1, self.warmup_epochs)
        else:
            progress = (epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            scale = self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (1.0 + math.cos(math.pi * progress))
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base_lr * scale


class EMAModel:
    """Exponential moving average of model parameters."""

    def __init__(self, model, decay: float = 0.999):
        self.decay = decay
        self.shadow = {name: param.data.clone().detach() for name, param in model.named_parameters() if param.requires_grad}

    def update(self, model):
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(param.data, alpha=1.0 - self.decay)

    def apply(self, model):
        for name, param in model.named_parameters():
            if name in self.shadow:
                param.data.copy_(self.shadow[name])


class Trainer:
    def __init__(self, model, config: dict, device: torch.device, output_dir: str | Path):
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        parameters = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            parameters,
            lr=float(config["learning_rate"]),
            weight_decay=float(config.get("weight_decay", 0.0)),
        )
        epochs = int(config["epochs"])
        warmup = int(config.get("warmup_epochs", max(5, epochs // 10)))
        self.scheduler = CosineWarmupScheduler(
            self.optimizer,
            warmup_epochs=warmup,
            total_epochs=epochs,
            min_lr_ratio=float(config.get("min_lr_ratio", 0.01)),
        )
        self.use_ema = bool(config.get("use_ema", True))
        self.ema = (
            EMAModel(model, decay=float(config.get("ema_decay", 0.999)))
            if self.use_ema
            else None
        )
        self.grad_accum = int(config.get("grad_accum", 1))

    def fit(self, loader: DataLoader) -> list[dict[str, float]]:
        history = []
        epochs = int(self.config["epochs"])
        for epoch in range(1, epochs + 1):
            self.scheduler.step(epoch)
            self.model.train()
            totals = defaultdict(float)
            count = 0
            self.optimizer.zero_grad(set_to_none=True)
            for step, (x, image, _) in enumerate(
                tqdm(loader, desc=f"epoch {epoch}/{epochs}", leave=False)
            ):
                x = x.to(self.device, non_blocking=True)
                image = image.to(self.device, non_blocking=True)
                outputs = self.model(x, image)
                z_augmented = self.model.encode_time(temporal_augment(x))
                z_fused_augmented = None
                if self.config.get("fusion_objective", "alignment") == "fused_temporal":
                    z_fused_augmented, _ = self.model.fusion(
                        z_augmented, outputs["visual"]
                    )
                loss, values = training_objective(
                    outputs["time"],
                    outputs["visual"],
                    z_augmented,
                    outputs["fused"],
                    self.config,
                    z_fused_augmented=z_fused_augmented,
                )
                group_start = (step // self.grad_accum) * self.grad_accum
                group_size = min(self.grad_accum, len(loader) - group_start)
                loss = loss / group_size
                loss.backward()
                if (step + 1) % self.grad_accum == 0 or (step + 1) == len(loader):
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), float(self.config.get("grad_clip", 5.0))
                    )
                    self.optimizer.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    if self.ema is not None:
                        self.ema.update(self.model)
                for key, value in values.items():
                    totals[key] += value * len(x)
                count += len(x)
            record = {key: value / max(count, 1) for key, value in totals.items()}
            record["epoch"] = epoch
            record["lr"] = self.optimizer.param_groups[0]["lr"]
            history.append(record)
            if epoch == 1 or epoch % int(self.config.get("log_every", 10)) == 0:
                print(f"epoch={epoch} loss={record['total']:.4f} cross={record['cross_modal']:.4f} lr={record['lr']:.2e}")

        # Apply EMA before saving
        if self.ema is not None:
            self.ema.apply(self.model)

        if bool(self.config.get("save_checkpoint", True)):
            torch.save(
                {"model": self.model.state_dict(), "history": history},
                self.output_dir / "checkpoint.pt",
            )
        return history

    @torch.no_grad()
    def embed(self, loader: DataLoader) -> dict[str, np.ndarray]:
        self.model.eval()
        buckets = defaultdict(list)
        indices = []
        for x, image, index in tqdm(loader, desc="extract embeddings", leave=False):
            outputs = self.model(x.to(self.device), image.to(self.device))
            for key in ("time", "visual", "gated_pre_refine", "fused", "gate"):
                buckets[key].append(outputs[key].cpu().numpy())
            indices.append(index.numpy())
        order = np.argsort(np.concatenate(indices))
        return {key: np.concatenate(value)[order] for key, value in buckets.items()}
