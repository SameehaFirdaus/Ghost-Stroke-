"""
Dataset generation, QuickDraw loading hook, step-delta preprocessing,
and leakage-free stroke-level train/val/test splitting.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import numpy as np
import torch
from torch.utils.data import Dataset


StrokeArray = np.ndarray  # Shape: (N_points, 2) for (x, y) coordinates


def generate_synthetic_strokes(
    num_strokes: int = 320,
    points_per_stroke: int = 64,
    seed: int = 42,
) -> Tuple[List[StrokeArray], List[str]]:
    """
    Generate diverse, smooth 2D hand-drawn trajectories out-of-the-box:
      - Spirals (Archimedean inward/outward spirals)
      - Waves (damped/modulated sine strokes)
      - Loops (Lissajous figure-8 and elliptical loops)
      - Curves (cubic Bezier sweeping arcs)
    """
    rng = np.random.default_rng(seed)
    strokes: List[StrokeArray] = []
    labels: List[str] = []
    families = ["spiral", "wave", "loop", "curve"]

    t = np.linspace(0.0, 1.0, points_per_stroke)

    for idx in range(num_strokes):
        family = families[idx % len(families)]
        noise = rng.normal(0.0, 0.004, size=(points_per_stroke, 2))
        rot_angle = rng.uniform(-np.pi / 4, np.pi / 4)
        scale = rng.uniform(0.75, 1.15)

        if family == "spiral":
            turns = rng.uniform(1.6, 2.5)
            theta = t * turns * 2.0 * np.pi + rng.uniform(0, np.pi)
            radius = 0.12 + 0.78 * t
            x = radius * np.cos(theta)
            y = radius * np.sin(theta)
        elif family == "wave":
            freq = rng.uniform(1.8, 3.2)
            amp = rng.uniform(0.28, 0.52)
            phase = rng.uniform(0, np.pi)
            x = -0.9 + 1.8 * t
            y = amp * np.sin(freq * 2.0 * np.pi * t + phase) * (0.65 + 0.35 * np.cos(np.pi * t))
        elif family == "loop":
            theta = t * 2.0 * np.pi + rng.uniform(-0.3, 0.3)
            a = rng.uniform(0.55, 0.85)
            b = rng.uniform(0.45, 0.80)
            freq_y = rng.choice([1.0, 2.0])
            x = a * np.sin(theta)
            y = b * np.sin(freq_y * theta + rng.uniform(-0.2, 0.2))
        else:  # smooth cubic Bezier curve
            p0 = np.array([-0.85, rng.uniform(-0.6, 0.6)])
            p1 = np.array([rng.uniform(-0.4, 0.2), rng.uniform(-0.95, 0.95)])
            p2 = np.array([rng.uniform(-0.1, 0.5), rng.uniform(-0.95, 0.95)])
            p3 = np.array([0.85, rng.uniform(-0.6, 0.6)])
            u = t[:, None]
            pts = (
                ((1 - u) ** 3) * p0
                + 3 * ((1 - u) ** 2) * u * p1
                + 3 * (1 - u) * (u ** 2) * p2
                + (u ** 3) * p3
            )
            x, y = pts[:, 0], pts[:, 1]

        coords = np.stack([x, y], axis=1) * scale
        cos_a, sin_a = np.cos(rot_angle), np.sin(rot_angle)
        rot_mat = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        coords = coords @ rot_mat.T + noise
        strokes.append(coords.astype(np.float32))
        labels.append(family)

    return strokes, labels


def load_quickdraw_ndjson(
    ndjson_path: Path,
    max_strokes: int = 500,
    target_points: int = 64,
) -> List[StrokeArray]:
    """
    Placeholder hook for Google Quick, Draw! simplified .ndjson files.
    Download any category from:
      https://console.cloud.google.com/storage/browser/quickdraw_dataset/full/simplified

    Each QuickDraw stroke is stored as [[x0, x1, ...], [y0, y1, ...]].
    We concatenate pen-down strokes, normalize to [-1, 1], and resample uniformly.
    """
    if not ndjson_path.exists():
        raise FileNotFoundError(
            f"QuickDraw file not found at {ndjson_path}. "
            "Use generate_synthetic_strokes() or place a QuickDraw .ndjson file here."
        )

    parsed: List[StrokeArray] = []
    with ndjson_path.open("r", encoding="utf-8") as f:
        for line in f:
            if len(parsed) >= max_strokes:
                break
            item = json.loads(line)
            drawing = item.get("drawing", [])
            if not drawing:
                continue
            # Flatten individual strokes into a continuous (x, y) trajectory
            xs = [pt for stroke in drawing for pt in stroke[0]]
            ys = [-pt for stroke in drawing for pt in stroke[1]]  # Flip y-axis for upright plot
            if len(xs) < 12:
                continue
            pts = np.stack([xs, ys], axis=1).astype(np.float32)
            pts -= pts.mean(axis=0, keepdims=True)
            max_abs = np.max(np.abs(pts)) + 1e-6
            pts /= max_abs

            # Uniform arc-length resampling
            old_t = np.linspace(0.0, 1.0, len(pts))
            new_t = np.linspace(0.0, 1.0, target_points)
            rx = np.interp(new_t, old_t, pts[:, 0])
            ry = np.interp(new_t, old_t, pts[:, 1])
            parsed.append(np.stack([rx, ry], axis=1).astype(np.float32))

    return parsed


def coords_to_deltas(stroke: StrokeArray) -> StrokeArray:
    """Convert raw (x, y) coordinates of shape (T, 2) into step deltas (dx, dy) of shape (T-1, 2)."""
    return np.diff(stroke, axis=0).astype(np.float32)


def deltas_to_coords(start_xy: np.ndarray, deltas: np.ndarray) -> StrokeArray:
    """Reconstruct absolute (x, y) coordinates from an initial point and delta sequence."""
    cumulative = np.cumsum(deltas, axis=0)
    return np.vstack([start_xy[None, :], start_xy[None, :] + cumulative]).astype(np.float32)


def split_strokes_no_leakage(
    strokes: List[StrokeArray],
    labels: Optional[List[str]] = None,
    train_ratio: float = 0.75,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, Tuple[List[StrokeArray], List[str]]]:
    """
    Split BEFORE building sliding windows so no segments from the same stroke
    appear in both training and validation/test sets (zero data leakage).
    """
    rng = np.random.default_rng(seed)
    indices = np.arange(len(strokes))
    rng.shuffle(indices)

    n_total = len(indices)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    labels = labels or ["stroke"] * n_total
    return {
        "train": ([strokes[i] for i in train_idx], [labels[i] for i in train_idx]),
        "val": ([strokes[i] for i in val_idx], [labels[i] for i in val_idx]),
        "test": ([strokes[i] for i in test_idx], [labels[i] for i in test_idx]),
    }


def compute_delta_stats(train_strokes: List[StrokeArray]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-axis mean and std strictly on the training split to prevent leakage."""
    all_deltas = np.concatenate([coords_to_deltas(s) for s in train_strokes], axis=0)
    mean = all_deltas.mean(axis=0).astype(np.float32)
    std = (all_deltas.std(axis=0) + 1e-6).astype(np.float32)
    return mean, std


class StrokeWindowDataset(Dataset):
    """Sliding-window dataset mapping W normalized step deltas -> next step delta."""

    def __init__(
        self,
        strokes: List[StrokeArray],
        window_size: int,
        delta_mean: np.ndarray,
        delta_std: np.ndarray,
    ) -> None:
        self.inputs: List[np.ndarray] = []
        self.targets: List[np.ndarray] = []

        for stroke in strokes:
            deltas = coords_to_deltas(stroke)
            norm_deltas = (deltas - delta_mean) / delta_std
            for start in range(len(norm_deltas) - window_size):
                x_win = norm_deltas[start : start + window_size]
                y_next = norm_deltas[start + window_size]
                self.inputs.append(x_win)
                self.targets.append(y_next)

        self.x_tensor = torch.tensor(np.array(self.inputs), dtype=torch.float32)
        self.y_tensor = torch.tensor(np.array(self.targets), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.x_tensor)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x_tensor[idx], self.y_tensor[idx]
