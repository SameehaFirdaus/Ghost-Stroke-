"""
PyTorch LSTM architecture for autoregressive 2D stroke / trajectory completion.
"""

from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn as nn


class StrokeLSTM(nn.Module):
    """
    Multi-layer LSTM predicting next normalized step delta (dx, dy)
    from a sequence of preceding step deltas.
    """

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
        """
        Args:
            x: Tensor of shape (batch, seq_len, 2)
        Returns:
            pred: Next-step delta prediction of shape (batch, 2)
            hidden: Updated (h_n, c_n) tuple
        """
        out, hidden = self.lstm(x, hidden)
        last_step = out[:, -1, :]
        pred = self.head(last_step)
        return pred, hidden

    @torch.no_grad()
    def rollout(
        self,
        context_norm_deltas: np.ndarray,
        num_future_steps: int,
        device: torch.device,
        window_size: int = 16,
    ) -> np.ndarray:
        """
        Autoregressively predict the remaining 60% of the trajectory step-by-step
        using a sliding context buffer of length `window_size` initialized from the
        observed 40% context deltas.
        """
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

        return np.array(predictions, dtype=np.float32)
