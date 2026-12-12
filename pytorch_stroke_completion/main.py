"""
End-to-end entry point for training and evaluating the PyTorch StrokeLSTM model.
Run locally or in Google Colab:
    python main.py
"""

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import StrokeConfig, get_device, set_seed
from dataset import (
    StrokeWindowDataset,
    compute_delta_stats,
    coords_to_deltas,
    deltas_to_coords,
    generate_synthetic_strokes,
    split_strokes_no_leakage,
)
from model import StrokeLSTM
from train import train_model
from visualize import save_comparison_figure, save_prediction_gif


def main() -> None:
    cfg = StrokeConfig()
    set_seed(cfg.seed)
    device = get_device()
    print(f"Using device: {device}")

    # 1. Generate synthetic strokes (or swap with load_quickdraw_ndjson)
    strokes, labels = generate_synthetic_strokes(
        num_strokes=cfg.num_strokes,
        points_per_stroke=cfg.points_per_stroke,
        seed=cfg.seed,
    )

    # 2. Stroke-level train / val / test split BEFORE windowing (prevents leakage)
    splits = split_strokes_no_leakage(
        strokes,
        labels=labels,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        seed=cfg.seed,
    )
    train_strokes, _ = splits["train"]
    val_strokes, _ = splits["val"]
    test_strokes, test_labels = splits["test"]

    # 3. Normalize deltas using training-split statistics only
    delta_mean, delta_std = compute_delta_stats(train_strokes)

    train_ds = StrokeWindowDataset(train_strokes, cfg.window_size, delta_mean, delta_std)
    val_ds = StrokeWindowDataset(val_strokes, cfg.window_size, delta_mean, delta_std)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    print(f"Train windows: {len(train_ds)} | Val windows: {len(val_ds)} | Test strokes: {len(test_strokes)}")

    # 4. Build & train PyTorch LSTM model
    model = StrokeLSTM(
        input_size=cfg.input_size,
        hidden_size=cfg.hidden_size,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        output_size=cfg.output_size,
    ).to(device)

    model, history = train_model(model, train_loader, val_loader, cfg, device)

    # 5. Autoregressive roll-out on a held-out test stroke (40% context -> 60% prediction)
    test_stroke = test_strokes[0]
    test_label = test_labels[0]
    deltas = coords_to_deltas(test_stroke)
    norm_deltas = (deltas - delta_mean) / delta_std

    ctx_len = int(len(norm_deltas) * cfg.context_ratio)
    fut_len = len(norm_deltas) - ctx_len

    pred_norm_deltas = model.rollout(
        norm_deltas[:ctx_len],
        num_future_steps=fut_len,
        device=device,
        window_size=cfg.window_size,
    )
    pred_deltas = pred_norm_deltas * delta_std + delta_mean

    context_coords = test_stroke[: ctx_len + 1]
    gt_future_coords = test_stroke[ctx_len:]
    pred_future_coords = deltas_to_coords(context_coords[-1], pred_deltas)

    # 6. Export outputs: stroke_comparison.png & stroke_prediction.gif
    save_comparison_figure(
        context_coords=context_coords,
        gt_future_coords=gt_future_coords,
        pred_future_coords=pred_future_coords,
        history=history,
        save_path=cfg.comparison_fig_path,
        stroke_label="Sameeha",
    )
    print(f"Saved comparison figure to {cfg.comparison_fig_path}")

    save_prediction_gif(
        context_coords=context_coords,
        gt_future_coords=gt_future_coords,
        pred_future_coords=pred_future_coords,
        save_path=cfg.gif_path,
    )
    print(f"Saved animated GIF to {cfg.gif_path}")


if __name__ == "__main__":
    main()
