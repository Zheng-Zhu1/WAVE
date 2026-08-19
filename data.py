from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class MTSData:
    x: np.ndarray
    y: np.ndarray | None


def _to_ntc(x: np.ndarray) -> np.ndarray:
    """Convert aeon's usual (N, C, T) output to (N, T, C)."""
    if x.ndim != 3:
        raise ValueError(f"Expected a 3-D MTS array, received shape {x.shape}")
    return np.transpose(x, (0, 2, 1)).astype(np.float32, copy=False)


def load_uea(name: str, root: str | Path) -> MTSData:
    try:
        from aeon.datasets import load_classification
    except ImportError as exc:
        raise ImportError("Install aeon with `pip install aeon` to load UEA data.") from exc

    root = Path(root)
    parts_x, parts_y = [], []
    for split in ("train", "test"):
        x, y = load_classification(
            name=name,
            split=split,
            extract_path=str(root),
            return_metadata=False,
        )
        if not isinstance(x, np.ndarray):
            raise ValueError(
                f"{name} contains unequal-length series. Pad/resample it to a dense "
                "(N,T,C) array before using this first implementation."
            )
        parts_x.append(_to_ntc(x))
        parts_y.append(np.asarray(y))
    return MTSData(np.concatenate(parts_x), np.concatenate(parts_y))


def load_npy(name: str, root: str | Path) -> MTSData:
    folder = Path(root) / name
    x = np.load(folder / "X.npy", allow_pickle=False).astype(np.float32)
    y_path = folder / "y.npy"
    y = np.load(y_path, allow_pickle=True) if y_path.exists() else None
    if x.ndim != 3:
        raise ValueError(f"X.npy must have shape (N,T,C), received {x.shape}")
    return MTSData(x, y)


def load_npy_single(filepath: str | Path) -> MTSData:
    """Load a single .npy file containing a dict with train_X/test_X/train_Y/test_Y."""
    archive = np.load(filepath, allow_pickle=True)
    if archive.ndim == 0:
        data = archive.item()
    else:
        data = archive
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict in {filepath}, got {type(data).__name__}")
    train_x = data["train_X"].astype(np.float32)
    test_x = data["test_X"].astype(np.float32)
    train_y = np.asarray(data["train_Y"])
    test_y = np.asarray(data["test_Y"])
    if train_x.ndim != 3 or test_x.ndim != 3:
        raise ValueError(
            f"Expected 3-D arrays in {filepath}, got train={train_x.shape} test={test_x.shape}"
        )
    x = np.concatenate([train_x, test_x])
    y = np.concatenate([train_y, test_y])
    return MTSData(x, y)


def load_dataset(config: dict) -> MTSData:
    source = config.get("source", "uea").lower()
    if source == "uea":
        return load_uea(config["name"], config["root"])
    if source == "npy":
        return load_npy(config["name"], config["root"])
    if source == "npy_single":
        return load_npy_single(config.get("filepath", Path(config["root"]) / f"{config['name']}.npy"))
    raise ValueError(f"Unsupported data source: {source}")


def normalize_mts(x: np.ndarray, mode: str = "per_channel") -> np.ndarray:
    x = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if mode == "none":
        return x
    if mode == "per_channel":
        axes = (0, 1)
    elif mode == "per_sample":
        axes = (1,)
    else:
        raise ValueError("normalize must be one of: none, per_channel, per_sample")
    mean = x.mean(axis=axes, keepdims=True)
    std = x.std(axis=axes, keepdims=True)
    return (x - mean) / np.maximum(std, 1e-6)


def temporal_augment(x: torch.Tensor) -> torch.Tensor:
    """Label-free augmentations: jitter, scaling, time warp, channel dropout, masking."""
    b, t, c = x.shape

    # 1. Per-channel scaling and shifting
    scale = torch.empty((b, 1, c), device=x.device).uniform_(0.85, 1.15)
    shift = torch.empty((b, 1, c), device=x.device).uniform_(-0.08, 0.08)
    noise = torch.randn_like(x) * 0.03
    out = x * scale + shift + noise

    # 2. Time warping (random interpolation)
    if t >= 10:
        warp_strength = 0.1
        for i in range(b):
            src = torch.linspace(0, t - 1, t, device=x.device)
            dst = src + torch.randn(t, device=x.device) * (t * warp_strength * 0.1)
            dst = dst.clamp(0, t - 1)
            for ch in range(c):
                # Warp the already jittered/scaled signal. Using ``x`` here would
                # silently discard every augmentation applied above.
                out[i, :, ch] = _interp1d(dst, src, out[i, :, ch].clone())

    # 3. Random time masking
    if t >= 10:
        mask_count = max(1, b // 4)
        indices = torch.randperm(b)[:mask_count]
        for i in indices:
            mask_len = torch.randint(1, max(2, int(t * 0.1)), (1,), device=x.device).item()
            start = torch.randint(0, max(1, t - mask_len), (1,), device=x.device).item()
            out[i, start : start + mask_len] = 0.0

    # 4. Channel dropout (zero out a random channel)
    if c >= 3:
        drop_count = max(1, b // 5)
        indices = torch.randperm(b)[:drop_count]
        for i in indices:
            ch = torch.randint(0, c, (1,), device=x.device).item()
            out[i, :, ch] = 0.0

    return out


def _interp1d(x_new: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Linear 1D interpolation."""
    idx = torch.searchsorted(x, x_new)
    idx = idx.clamp(1, len(x) - 1)
    x0, x1 = x[idx - 1], x[idx]
    y0, y1 = y[idx - 1], y[idx]
    w = ((x_new - x0) / (x1 - x0 + 1e-8)).clamp(0, 1)
    return y0 + w * (y1 - y0)


class MultiviewDataset(Dataset):
    def __init__(
        self,
        x: np.ndarray,
        image_loader: Callable[[int], torch.Tensor],
        visual_indices: np.ndarray | None = None,
    ) -> None:
        self.x = torch.from_numpy(x).float()
        self.image_loader = image_loader
        self.visual_indices = np.arange(len(x)) if visual_indices is None else visual_indices

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, index: int):
        return self.x[index], self.image_loader(int(self.visual_indices[index])), index
