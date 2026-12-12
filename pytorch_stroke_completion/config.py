"""
Configuration and device management for Hand-Drawn Trajectory / Stroke Completion.
Supports automatic CPU / CUDA detection for local and Google Colab execution.
"""

from dataclasses import dataclass
from pathlib import Path
import random
import numpy as np
import torch


@dataclass
class StrokeConfig:
    # Dataset parameters
    num_strokes: int = 320
    points_per_stroke: int = 64
    train_ratio: float = 0.75
    val_ratio: float = 0.15
    test_ratio: float = 0.10
    window_size: int = 16
    context_ratio: float = 0.40  # First 40% used as context; remaining 60% predicted

    # Model architecture parameters
    input_size: int = 2          # Normalized step deltas (dx, dy)
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.15
    output_size: int = 2         # Predicted next step delta (dx, dy)

    # Optimization parameters
    batch_size: int = 32
    epochs: int = 40
    learning_rate: float = 1e-3
    grad_clip: float = 1.0
    seed: int = 42

    # Output artifacts
    output_dir: Path = Path("outputs")
    checkpoint_path: Path = Path("outputs/stroke_lstm_best.pt")
    comparison_fig_path: Path = Path("outputs/stroke_comparison.png")
    gif_path: Path = Path("outputs/stroke_prediction.gif")


def get_device() -> torch.device:
    """Auto-detect CUDA GPU if available, otherwise fall back to CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
