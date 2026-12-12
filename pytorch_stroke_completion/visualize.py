"""
Visualization utilities:
1. High-resolution 2-panel comparison figure (outputs/stroke_comparison.png)
2. Step-by-step animated GIF for LinkedIn / presentations (outputs/stroke_prediction.gif)
"""

from pathlib import Path
from typing import Dict, List
import io
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def save_comparison_figure(
    context_coords: np.ndarray,
    gt_future_coords: np.ndarray,
    pred_future_coords: np.ndarray,
    history: Dict[str, List[float]],
    save_path: Path,
    stroke_label: str = "Sameeha",
) -> None:
    """
    Save a crisp, high-resolution 2-panel comparison figure:
      Panel 1: Input stroke (solid dark blue), LSTM autoregressive continuation
               (dashed orange/red), and ground-truth continuation (dotted grey/green).
      Panel 2: Training & validation MSE loss curves across epochs.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel 1: Trajectory Completion
    ax1.set_facecolor("#F8FAFC")
    ax1.plot(
        context_coords[:, 0],
        context_coords[:, 1],
        color="#1E3A8A",
        linewidth=2.8,
        label="Input Context (40%)",
        zorder=4,
    )
    ax1.plot(
        gt_future_coords[:, 0],
        gt_future_coords[:, 1],
        color="#10B981",
        linestyle=":",
        linewidth=2.2,
        alpha=0.85,
        label="Ground-Truth Continuation (60%)",
        zorder=2,
    )
    ax1.plot(
        pred_future_coords[:, 0],
        pred_future_coords[:, 1],
        color="#EA580C",
        linestyle="--",
        linewidth=2.5,
        label="LSTM Autoregressive Roll-out",
        zorder=3,
    )
    ax1.scatter(
        [context_coords[-1, 0]],
        [context_coords[-1, 1]],
        color="#1E3A8A",
        s=48,
        zorder=5,
        label="Handoff Point",
    )

    ax1.set_title(
        f"Autoregressive Stroke Completion ({stroke_label.title()})",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax1.set_xlabel("Normalized X", fontsize=10, color="#475569")
    ax1.set_ylabel("Normalized Y", fontsize=10, color="#475569")
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.grid(True, linestyle="--", linewidth=0.6, color="#E2E8F0")
    ax1.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.8)

    # Panel 2: Training & Validation Loss Curve
    ax2.set_facecolor("#F8FAFC")
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    ax2.plot(
        epochs,
        history["train_loss"],
        color="#1E3A8A",
        linewidth=2.2,
        label="Train MSE Loss",
    )
    ax2.plot(
        epochs,
        history["val_loss"],
        color="#EA580C",
        linewidth=2.2,
        linestyle="--",
        label="Validation MSE Loss",
    )
    ax2.set_title(
        "Training & Validation Loss Curve",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax2.set_xlabel("Epoch", fontsize=10, color="#475569")
    ax2.set_ylabel("MSE Loss (Normalized Deltas)", fontsize=10, color="#475569")
    ax2.grid(True, linestyle="--", linewidth=0.6, color="#E2E8F0")
    ax2.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=9)

    fig.tight_layout(pad=2.2)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_prediction_gif(
    context_coords: np.ndarray,
    gt_future_coords: np.ndarray,
    pred_future_coords: np.ndarray,
    save_path: Path,
    fps: int = 15,
) -> None:
    """
    Export an animated GIF showing the input stroke drawn first, followed by
    step-by-step LSTM autoregressive continuation against ground truth.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    all_pts = np.vstack([context_coords, gt_future_coords, pred_future_coords])
    pad = 0.18
    xlim = (float(all_pts[:, 0].min() - pad), float(all_pts[:, 0].max() + pad))
    ylim = (float(all_pts[:, 1].min() - pad), float(all_pts[:, 1].max() + pad))

    frames: List[Image.Image] = []
    n_ctx = len(context_coords)
    n_fut = len(pred_future_coords)
    total_frames = n_ctx + n_fut

    for step in range(2, total_frames + 1, 2):
        fig, ax = plt.subplots(figsize=(5.6, 5.0), dpi=130)
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#F8FAFC")

        # Draw ground-truth guide lightly in background
        ax.plot(
            gt_future_coords[:, 0],
            gt_future_coords[:, 1],
            color="#94A3B8",
            linestyle=":",
            linewidth=1.8,
            label="Ground Truth",
        )

        ctx_end = min(step, n_ctx)
        ax.plot(
            context_coords[:ctx_end, 0],
            context_coords[:ctx_end, 1],
            color="#1E3A8A",
            linewidth=2.8,
            label="Input Context (40%)",
        )

        if step > n_ctx:
            pred_end = step - n_ctx
            ax.plot(
                pred_future_coords[:pred_end, 0],
                pred_future_coords[:pred_end, 1],
                color="#EA580C",
                linestyle="--",
                linewidth=2.6,
                label="LSTM Roll-out (60%)",
            )
            ax.scatter(
                [pred_future_coords[pred_end - 1, 0]],
                [pred_future_coords[pred_end - 1, 1]],
                color="#EA580C",
                s=42,
                zorder=5,
            )

        phase = "Observing Context" if step <= n_ctx else "Autoregressive Roll-out"
        ax.set_title(f"LSTM Stroke Completion — {phase}", fontsize=11, fontweight="bold", color="#0F172A")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.grid(True, linestyle="--", linewidth=0.5, color="#E2E8F0")
        ax.legend(loc="upper right", fontsize=8, frameon=True, facecolor="#FFFFFF")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.Palette.ADAPTIVE))

    # Hold final frame briefly
    frames.extend([frames[-1]] * 10)
    frames[0].save(
        save_path,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / fps),
        loop=0,
    )
