"""
Training and validation pipeline using MSELoss and Adam optimizer.
"""

from typing import Dict, List, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import StrokeConfig
from model import StrokeLSTM


def evaluate_epoch(
    model: StrokeLSTM,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            pred, _ = model(x_batch)
            loss = criterion(pred, y_batch)
            total_loss += loss.item() * x_batch.size(0)
            total_samples += x_batch.size(0)

    return total_loss / max(total_samples, 1)


def train_model(
    model: StrokeLSTM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: StrokeConfig,
    device: torch.device,
) -> Tuple[StrokeLSTM, Dict[str, List[float]]]:
    """Train the LSTM with MSELoss + Adam and log train vs. validation loss per epoch."""
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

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
            print(
                f"Epoch {epoch:02d}/{cfg.epochs:02d} | "
                f"Train MSE: {train_loss:.6f} | Val MSE: {val_loss:.6f}"
            )

    model.load_state_dict(torch.load(cfg.checkpoint_path, map_location=device))
    return model, history
