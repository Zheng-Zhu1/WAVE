from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


PALETTE = [
    "#2563EB", "#DC2626", "#059669", "#9333EA", "#EA580C",
    "#0891B2", "#DB2777", "#65A30D", "#4F46E5", "#A16207",
]
RENDERER_VERSION = "2"


class WaveformRenderer:
    """Render deterministic, annotation-free MTS plots for the vision branch."""

    def __init__(self, config: dict, dataset_name: str, x: np.ndarray, preprocess=None):
        self.width = int(config.get("width", 224))
        self.height = int(config.get("height", 224))
        self.line_width = int(config.get("line_width", 2))
        self.layout = config.get("layout", "panels")
        self.background = config.get("background", "white")
        self.x = x
        self.preprocess = preprocess
        max_channels = int(config.get("max_channels", 12))
        if x.shape[2] > max_channels:
            # Unsupervised, dataset-level selection; never consult class labels.
            temporal_change = np.mean(np.diff(x, axis=1) ** 2, axis=(0, 1))
            self.channel_indices = np.sort(np.argsort(temporal_change)[-max_channels:])
        else:
            self.channel_indices = np.arange(x.shape[2])
        channel_key = ",".join(map(str, self.channel_indices.tolist()))
        data_hash = hashlib.sha1()
        contiguous_x = np.ascontiguousarray(x)
        data_hash.update(str(contiguous_x.shape).encode())
        data_hash.update(str(contiguous_x.dtype).encode())
        data_hash.update(memoryview(contiguous_x).cast("B"))
        signature = "|".join(
            [
                RENDERER_VERSION,
                str(self.width),
                str(self.height),
                str(self.line_width),
                str(self.layout),
                str(self.background),
                channel_key,
                ",".join(PALETTE),
                data_hash.hexdigest(),
            ]
        )
        cache_key = hashlib.sha1(signature.encode()).hexdigest()[:12]
        self.cache = Path(config.get("cache_dir", "data/waveform_cache")) / dataset_name / cache_key
        self.cache.mkdir(parents=True, exist_ok=True)

    def _path(self, index: int) -> Path:
        return self.cache / f"{index:06d}.png"

    def render(self, sample: np.ndarray) -> Image.Image:
        sample = sample[:, self.channel_indices]
        if sample.shape[0] > self.width:
            keep = np.linspace(0, sample.shape[0] - 1, self.width).astype(int)
            sample = sample[keep]
        image = Image.new("RGB", (self.width, self.height), self.background)
        draw = ImageDraw.Draw(image)
        t, channels = sample.shape
        margin = 5
        panel_h = (self.height - 2 * margin) / channels if self.layout == "panels" else self.height - 2 * margin
        xs = np.linspace(margin, self.width - margin - 1, t)

        for c in range(channels):
            values = sample[:, c].astype(np.float64)
            lo, hi = np.percentile(values, [1, 99])
            if hi - lo < 1e-8:
                scaled = np.full_like(values, 0.5)
            else:
                scaled = np.clip((values - lo) / (hi - lo), 0, 1)
            if self.layout == "panels":
                top = margin + c * panel_h
                ys = top + (1.0 - scaled) * max(panel_h - 2, 1)
            elif self.layout == "overlay":
                ys = margin + (1.0 - scaled) * (self.height - 2 * margin)
            else:
                raise ValueError("waveform.layout must be panels or overlay")
            points = [(float(px), float(py)) for px, py in zip(xs, ys)]
            draw.line(points, fill=PALETTE[c % len(PALETTE)], width=self.line_width)
        return image

    def ensure_cache(self) -> None:
        for i, sample in enumerate(self.x):
            path = self._path(i)
            if not path.exists():
                self.render(sample).save(path, optimize=True)

    def render_representative(self, index: int, cluster_id: int) -> Image.Image:
        """Render a sample waveform with a cluster annotation."""
        image = self.render(self.x[index])
        draw = ImageDraw.Draw(image)
        label = f"Cluster {cluster_id}  (sample #{index})"
        bbox = draw.textbbox((0, 0), label)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        # Semi-transparent banner at the top
        banner = Image.new("RGBA", (text_w + 12, text_h + 6), (0, 0, 0, 140))
        image = image.convert("RGBA")
        image.paste(banner, (4, 4), banner)
        draw = ImageDraw.Draw(image)
        draw.text((10, 7), label, fill=(255, 255, 255, 255))
        return image.convert("RGB")

    def load(self, index: int) -> torch.Tensor:
        import torch

        path = self._path(index)
        if not path.exists():
            self.render(self.x[index]).save(path, optimize=True)
        with Image.open(path) as image:
            image = image.convert("RGB")
            if self.preprocess is not None:
                return self.preprocess(image)
            arr = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
            return torch.from_numpy(arr)
