export interface PyTorchFileEntry {
  filename: string;
  description: string;
  code: string;
}

export const PYTORCH_PROJECT_FILES: PyTorchFileEntry[] = [
  {
    filename: 'config.py',
    description: 'Hyperparameters, reproducibility seed, and CPU/CUDA auto-detection.',
    code: `from dataclasses import dataclass
from pathlib import Path
import random
import numpy as np
import torch


@dataclass
class StrokeConfig:
    num_strokes: int = 320
    points_per_stroke: int = 64
    train_ratio: float = 0.75
    val_ratio: float = 0.15
    test_ratio: float = 0.10
    window_size: int = 16
    context_ratio: float = 0.40

    input_size: int = 2
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.15
    output_size: int = 2

    batch_size: int = 32
    epochs: int = 40
    learning_rate: float = 1e-3
    grad_clip: float = 1.0
    seed: int = 42

    output_dir: Path = Path("outputs")
    checkpoint_path: Path = Path("outputs/stroke_lstm_best.pt")
    comparison_fig_path: Path = Path("outputs/stroke_comparison.png")
    gif_path: Path = Path("outputs/stroke_prediction.gif")


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)`,
  },
  {
    filename: 'dataset.py',
    description: 'Synthetic stroke generator, QuickDraw .ndjson loader, delta normalization, and leakage-free split.',
    code: `from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import numpy as np
import torch
from torch.utils.data import Dataset

StrokeArray = np.ndarray


def generate_synthetic_strokes(
    num_strokes: int = 320,
    points_per_stroke: int = 64,
    seed: int = 42,
) -> Tuple[List[StrokeArray], List[str]]:
    rng = np.random.default_rng(seed)
    strokes, labels = [], []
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
            x, y = radius * np.cos(theta), radius * np.sin(theta)
        elif family == "wave":
            freq = rng.uniform(1.8, 3.2)
            amp = rng.uniform(0.28, 0.52)
            phase = rng.uniform(0, np.pi)
            x = -0.9 + 1.8 * t
            y = amp * np.sin(freq * 2.0 * np.pi * t + phase) * (0.65 + 0.35 * np.cos(np.pi * t))
        elif family == "loop":
            theta = t * 2.0 * np.pi + rng.uniform(-0.3, 0.3)
            a, b = rng.uniform(0.55, 0.85), rng.uniform(0.45, 0.80)
            freq_y = rng.choice([1.0, 2.0])
            x = a * np.sin(theta)
            y = b * np.sin(freq_y * theta + rng.uniform(-0.2, 0.2))
        else:
            p0 = np.array([-0.85, rng.uniform(-0.6, 0.6)])
            p1 = np.array([rng.uniform(-0.4, 0.2), rng.uniform(-0.95, 0.95)])
            p2 = np.array([rng.uniform(-0.1, 0.5), rng.uniform(-0.95, 0.95)])
            p3 = np.array([0.85, rng.uniform(-0.6, 0.6)])
            u = t[:, None]
            pts = ((1 - u) ** 3) * p0 + 3 * ((1 - u) ** 2) * u * p1 + 3 * (1 - u) * (u ** 2) * p2 + (u ** 3) * p3
            x, y = pts[:, 0], pts[:, 1]

        coords = np.stack([x, y], axis=1) * scale
        cos_a, sin_a = np.cos(rot_angle), np.sin(rot_angle)
        coords = coords @ np.array([[cos_a, -sin_a], [sin_a, cos_a]]).T + noise
        strokes.append(coords.astype(np.float32))
        labels.append(family)

    return strokes, labels


def load_quickdraw_ndjson(ndjson_path: Path, max_strokes: int = 500, target_points: int = 64) -> List[StrokeArray]:
    """Plug in any Google Quick, Draw! simplified .ndjson file."""
    parsed = []
    with ndjson_path.open("r", encoding="utf-8") as f:
        for line in f:
            if len(parsed) >= max_strokes:
                break
            drawing = json.loads(line).get("drawing", [])
            xs = [pt for stroke in drawing for pt in stroke[0]]
            ys = [-pt for stroke in drawing for pt in stroke[1]]
            if len(xs) < 12:
                continue
            pts = np.stack([xs, ys], axis=1).astype(np.float32)
            pts -= pts.mean(axis=0, keepdims=True)
            pts /= np.max(np.abs(pts)) + 1e-6
            old_t, new_t = np.linspace(0, 1, len(pts)), np.linspace(0, 1, target_points)
            parsed.append(np.stack([np.interp(new_t, old_t, pts[:, 0]), np.interp(new_t, old_t, pts[:, 1])], axis=1).astype(np.float32))
    return parsed


def coords_to_deltas(stroke: StrokeArray) -> StrokeArray:
    return np.diff(stroke, axis=0).astype(np.float32)


def deltas_to_coords(start_xy: np.ndarray, deltas: np.ndarray) -> StrokeArray:
    return np.vstack([start_xy[None, :], start_xy[None, :] + np.cumsum(deltas, axis=0)]).astype(np.float32)


def split_strokes_no_leakage(strokes, labels=None, train_ratio=0.75, val_ratio=0.15, seed=42):
    rng = np.random.default_rng(seed)
    indices = np.arange(len(strokes))
    rng.shuffle(indices)
    n_train = int(len(indices) * train_ratio)
    n_val = int(len(indices) * val_ratio)
    labels = labels or ["stroke"] * len(indices)
    return {
        "train": ([strokes[i] for i in indices[:n_train]], [labels[i] for i in indices[:n_train]]),
        "val": ([strokes[i] for i in indices[n_train:n_train+n_val]], [labels[i] for i in indices[n_train:n_train+n_val]]),
        "test": ([strokes[i] for i in indices[n_train+n_val:]], [labels[i] for i in indices[n_train+n_val:]]),
    }


def compute_delta_stats(train_strokes: List[StrokeArray]) -> Tuple[np.ndarray, np.ndarray]:
    all_deltas = np.concatenate([coords_to_deltas(s) for s in train_strokes], axis=0)
    return all_deltas.mean(axis=0).astype(np.float32), (all_deltas.std(axis=0) + 1e-6).astype(np.float32)


class StrokeWindowDataset(Dataset):
    def __init__(self, strokes: List[StrokeArray], window_size: int, delta_mean: np.ndarray, delta_std: np.ndarray) -> None:
        inputs, targets = [], []
        for stroke in strokes:
            norm_deltas = (coords_to_deltas(stroke) - delta_mean) / delta_std
            for start in range(len(norm_deltas) - window_size):
                inputs.append(norm_deltas[start : start + window_size])
                targets.append(norm_deltas[start + window_size])
        self.x_tensor = torch.tensor(np.array(inputs), dtype=torch.float32)
        self.y_tensor = torch.tensor(np.array(targets), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.x_tensor)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x_tensor[idx], self.y_tensor[idx]`,
  },
  {
    filename: 'model.py',
    description: 'Configurable PyTorch StrokeLSTM architecture and sliding-window autoregressive rollout.',
    code: `from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn as nn


class StrokeLSTM(nn.Module):
    def __init__(
        self,
        input_size: int = 2,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.15,
        output_size: int = 2,
    ) -> None:
        super().__init__()
        effective_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=effective_dropout,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, output_size),
        )

    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        out, hidden = self.lstm(x, hidden)
        pred = self.head(out[:, -1, :])
        return pred, hidden

    @torch.no_grad()
    def rollout(
        self,
        context_norm_deltas: np.ndarray,
        num_future_steps: int,
        device: torch.device,
        window_size: int = 16,
    ) -> np.ndarray:
        self.eval()
        buffer = [row.copy() for row in context_norm_deltas]
        predictions = []

        for _ in range(num_future_steps):
            window = np.array(buffer[-window_size:], dtype=np.float32)
            x_win = torch.tensor(window, dtype=torch.float32, device=device).unsqueeze(0)
            pred, _ = self.forward(x_win, None)
            pred_np = pred.squeeze(0).cpu().numpy()
            predictions.append(pred_np)
            buffer.append(pred_np)

        return np.array(predictions, dtype=np.float32)`,
  },
  {
    filename: 'train.py',
    description: 'MSELoss + Adam training loop with gradient clipping and validation checkpointing.',
    code: `from typing import Dict, List, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from config import StrokeConfig
from model import StrokeLSTM


def evaluate_epoch(model: StrokeLSTM, loader: DataLoader, criterion: nn.Module, device: torch.device) -> float:
    model.eval()
    total_loss, total_samples = 0.0, 0
    with torch.no_grad():
        for x_batch, y_batch in loader:
            pred, _ = model(x_batch.to(device))
            total_loss += criterion(pred, y_batch.to(device)).item() * x_batch.size(0)
            total_samples += x_batch.size(0)
    return total_loss / max(total_samples, 1)


def train_model(
    model: StrokeLSTM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: StrokeConfig,
    device: torch.device,
) -> Tuple[StrokeLSTM, Dict[str, List[float]]]:
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss, seen = 0.0, 0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            pred, _ = model(x_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            running_loss += loss.item() * x_batch.size(0)
            seen += x_batch.size(0)

        train_loss = running_loss / max(seen, 1)
        val_loss = evaluate_epoch(model, val_loader, criterion, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), cfg.checkpoint_path)

        if epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs:
            print(f"Epoch {epoch:02d}/{cfg.epochs:02d} | Train MSE: {train_loss:.6f} | Val MSE: {val_loss:.6f}")

    model.load_state_dict(torch.load(cfg.checkpoint_path, map_location=device))
    return model, history`,
  },
  {
    filename: 'visualize.py',
    description: 'Generates crisp 2-panel stroke_comparison.png and animated stroke_prediction.gif.',
    code: `from pathlib import Path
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
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")

    ax1.set_facecolor("#F8FAFC")
    ax1.plot(context_coords[:, 0], context_coords[:, 1], color="#1E3A8A", linewidth=2.8, label="Input Context (40%)")
    ax1.plot(gt_future_coords[:, 0], gt_future_coords[:, 1], color="#10B981", linestyle=":", linewidth=2.2, label="Ground-Truth Continuation (60%)")
    ax1.plot(pred_future_coords[:, 0], pred_future_coords[:, 1], color="#EA580C", linestyle="--", linewidth=2.5, label="LSTM Autoregressive Roll-out")
    ax1.scatter([context_coords[-1, 0]], [context_coords[-1, 1]], color="#1E3A8A", s=48, zorder=5)
    ax1.set_title(f"Autoregressive Stroke Completion ({stroke_label.title()})", fontweight="bold")
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.grid(True, linestyle="--", linewidth=0.6, color="#E2E8F0")
    ax1.legend(frameon=True, facecolor="#FFFFFF")

    ax2.set_facecolor("#F8FAFC")
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    ax2.plot(epochs, history["train_loss"], color="#1E3A8A", linewidth=2.2, label="Train MSE Loss")
    ax2.plot(epochs, history["val_loss"], color="#EA580C", linewidth=2.2, linestyle="--", label="Validation MSE Loss")
    ax2.set_title("Training & Validation Loss Curve", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("MSE Loss")
    ax2.grid(True, linestyle="--", linewidth=0.6, color="#E2E8F0")
    ax2.legend(frameon=True, facecolor="#FFFFFF")

    fig.tight_layout(pad=2.2)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_prediction_gif(context_coords, gt_future_coords, pred_future_coords, save_path: Path, fps: int = 15) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    all_pts = np.vstack([context_coords, gt_future_coords, pred_future_coords])
    pad = 0.18
    xlim = (float(all_pts[:, 0].min() - pad), float(all_pts[:, 0].max() + pad))
    ylim = (float(all_pts[:, 1].min() - pad), float(all_pts[:, 1].max() + pad))
    frames, n_ctx = [], len(context_coords)

    for step in range(2, n_ctx + len(pred_future_coords) + 1, 2):
        fig, ax = plt.subplots(figsize=(5.6, 5.0), dpi=130)
        ax.set_facecolor("#F8FAFC")
        ax.plot(gt_future_coords[:, 0], gt_future_coords[:, 1], color="#94A3B8", linestyle=":", linewidth=1.8, label="Ground Truth")
        ax.plot(context_coords[:min(step, n_ctx), 0], context_coords[:min(step, n_ctx), 1], color="#1E3A8A", linewidth=2.8, label="Input Context (40%)")
        if step > n_ctx:
            pred_end = step - n_ctx
            ax.plot(pred_future_coords[:pred_end, 0], pred_future_coords[:pred_end, 1], color="#EA580C", linestyle="--", linewidth=2.6, label="LSTM Roll-out (60%)")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.grid(True, linestyle="--", linewidth=0.5, color="#E2E8F0")
        ax.legend(loc="upper right", fontsize=8)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.Palette.ADAPTIVE))

    frames.extend([frames[-1]] * 10)
    frames[0].save(save_path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)`,
  },
  {
    filename: 'main.py',
    description: 'End-to-end training, 40%->60% autoregressive rollout, and figure/GIF export.',
    code: `from torch.utils.data import DataLoader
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

    strokes, labels = generate_synthetic_strokes(cfg.num_strokes, cfg.points_per_stroke, cfg.seed)
    splits = split_strokes_no_leakage(strokes, labels, cfg.train_ratio, cfg.val_ratio, cfg.seed)
    train_strokes, _ = splits["train"]
    val_strokes, _ = splits["val"]
    test_strokes, test_labels = splits["test"]

    delta_mean, delta_std = compute_delta_stats(train_strokes)
    train_ds = StrokeWindowDataset(train_strokes, cfg.window_size, delta_mean, delta_std)
    val_ds = StrokeWindowDataset(val_strokes, cfg.window_size, delta_mean, delta_std)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    model = StrokeLSTM(
        input_size=cfg.input_size,
        hidden_size=cfg.hidden_size,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        output_size=cfg.output_size,
    ).to(device)

    model, history = train_model(model, train_loader, val_loader, cfg, device)

    test_stroke, test_label = test_strokes[0], test_labels[0]
    norm_deltas = (coords_to_deltas(test_stroke) - delta_mean) / delta_std
    ctx_len = int(len(norm_deltas) * cfg.context_ratio)
    fut_len = len(norm_deltas) - ctx_len

    pred_norm = model.rollout(norm_deltas[:ctx_len], fut_len, device, window_size=cfg.window_size)
    pred_deltas = pred_norm * delta_std + delta_mean

    context_coords = test_stroke[: ctx_len + 1]
    gt_future_coords = test_stroke[ctx_len:]
    pred_future_coords = deltas_to_coords(context_coords[-1], pred_deltas)

    save_comparison_figure(context_coords, gt_future_coords, pred_future_coords, history, cfg.comparison_fig_path, "Sameeha")
    save_prediction_gif(context_coords, gt_future_coords, pred_future_coords, cfg.gif_path)


if __name__ == "__main__":
    main()`,
  },
];

/**
 * Build a self-contained Google Colab .ipynb notebook using the active hyperparameters.
 */
export function buildColabNotebookJson(params: {
  hiddenSize: number;
  numLayers: number;
  dropout: number;
  learningRate: number;
  epochs: number;
  windowSize: number;
  contextRatio: number;
}): string {
  const nb = {
    nbformat: 4,
    nbformat_minor: 0,
    metadata: {
      colab: { provenance: [], name: 'stroke_lstm_completion.ipynb' },
      kernelspec: { name: 'python3', display_name: 'Python 3' },
    },
    cells: [
      {
        cell_type: 'markdown',
        metadata: {},
        source: [
          '# Hand-Drawn Trajectory / Stroke Completion with PyTorch LSTM\n',
          'Self-contained Colab notebook matching your exact configured hyperparameters.',
        ],
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: [
          'import torch, torch.nn as nn\n',
          'import numpy as np\n',
          'import matplotlib.pyplot as plt\n',
          'from torch.utils.data import Dataset, DataLoader\n',
          'from pathlib import Path\n',
          'from PIL import Image\n',
          'import io\n\n',
          `HIDDEN_SIZE = ${params.hiddenSize}\n`,
          `NUM_LAYERS = ${params.numLayers}\n`,
          `DROPOUT = ${params.dropout}\n`,
          `LEARNING_RATE = ${params.learningRate}\n`,
          `EPOCHS = ${params.epochs}\n`,
          `WINDOW_SIZE = ${params.windowSize}\n`,
          `CONTEXT_RATIO = ${params.contextRatio}\n`,
          'device = torch.device("cuda" if torch.cuda.is_available() else "cpu")\n',
          'print("Running on device:", device)\n',
        ],
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: [
          PYTORCH_PROJECT_FILES.find((f) => f.filename === 'dataset.py')!.code + '\n',
        ],
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: [
          PYTORCH_PROJECT_FILES.find((f) => f.filename === 'model.py')!.code + '\n',
        ],
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: [
          PYTORCH_PROJECT_FILES.find((f) => f.filename === 'visualize.py')!.code + '\n',
        ],
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: [
          'torch.manual_seed(42)\n',
          'strokes, labels = generate_synthetic_strokes(320, 64, seed=42)\n',
          'splits = split_strokes_no_leakage(strokes, labels, 0.75, 0.15, seed=42)\n',
          'train_strokes, _ = splits["train"]\n',
          'val_strokes, _ = splits["val"]\n',
          'test_strokes, test_labels = splits["test"]\n\n',
          'delta_mean, delta_std = compute_delta_stats(train_strokes)\n',
          'train_loader = DataLoader(StrokeWindowDataset(train_strokes, WINDOW_SIZE, delta_mean, delta_std), batch_size=32, shuffle=True)\n',
          'val_loader = DataLoader(StrokeWindowDataset(val_strokes, WINDOW_SIZE, delta_mean, delta_std), batch_size=32, shuffle=False)\n\n',
          'model = StrokeLSTM(2, HIDDEN_SIZE, NUM_LAYERS, DROPOUT, 2).to(device)\n',
          'criterion = nn.MSELoss()\n',
          'optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)\n',
          'history = {"train_loss": [], "val_loss": []}\n\n',
          'for epoch in range(1, EPOCHS + 1):\n',
          '    model.train()\n',
          '    tr_loss, seen = 0.0, 0\n',
          '    for xb, yb in train_loader:\n',
          '        xb, yb = xb.to(device), yb.to(device)\n',
          '        optimizer.zero_grad()\n',
          '        pred, _ = model(xb)\n',
          '        loss = criterion(pred, yb)\n',
          '        loss.backward()\n',
          '        nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n',
          '        optimizer.step()\n',
          '        tr_loss += loss.item() * xb.size(0)\n',
          '        seen += xb.size(0)\n',
          '    model.eval()\n',
          '    vl_loss, v_seen = 0.0, 0\n',
          '    with torch.no_grad():\n',
          '        for xb, yb in val_loader:\n',
          '            pred, _ = model(xb.to(device))\n',
          '            vl_loss += criterion(pred, yb.to(device)).item() * xb.size(0)\n',
          '            v_seen += xb.size(0)\n',
          '    history["train_loss"].append(tr_loss / seen)\n',
          '    history["val_loss"].append(vl_loss / v_seen)\n',
          '    if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:\n',
          '        print(f"Epoch {epoch:02d}/{EPOCHS} | Train MSE: {history[\'train_loss\'][-1]:.5f} | Val MSE: {history[\'val_loss\'][-1]:.5f}")\n\n',
          'test_stroke, test_label = test_strokes[0], test_labels[0]\n',
          'norm_d = (coords_to_deltas(test_stroke) - delta_mean) / delta_std\n',
          'ctx_len = int(len(norm_d) * CONTEXT_RATIO)\n',
          'pred_norm = model.rollout(norm_d[:ctx_len], len(norm_d) - ctx_len, device, window_size=WINDOW_SIZE)\n',
          'pred_deltas = pred_norm * delta_std + delta_mean\n',
          'context_coords = test_stroke[:ctx_len + 1]\n',
          'gt_future_coords = test_stroke[ctx_len:]\n',
          'pred_future_coords = deltas_to_coords(context_coords[-1], pred_deltas)\n\n',
          'save_comparison_figure(context_coords, gt_future_coords, pred_future_coords, history, Path("stroke_comparison.png"), "Sameeha")\n',
          'save_prediction_gif(context_coords, gt_future_coords, pred_future_coords, Path("stroke_prediction.gif"))\n',
          'print("Generated stroke_comparison.png and stroke_prediction.gif!")\n',
        ],
      },
    ],
  };
  return JSON.stringify(nb, null, 2);
}
