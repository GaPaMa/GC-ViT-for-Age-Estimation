"""Regression objectives used in the GC-ViT age-estimation study."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class CompositeRegressionLoss(nn.Module):
    """MAE combined with MSE or SmoothL1 as a stabilising secondary term."""

    def __init__(
        self,
        mae_weight: float = 0.7,
        secondary: str = "smooth_l1",
        secondary_weight: float | None = None,
    ) -> None:
        super().__init__()
        if not 0.0 <= mae_weight <= 1.0:
            raise ValueError("mae_weight must be in [0, 1]")
        secondary = secondary.lower()
        if secondary not in {"mse", "smooth_l1"}:
            raise ValueError("secondary must be 'mse' or 'smooth_l1'")
        self.mae_weight = float(mae_weight)
        self.secondary_weight = (
            1.0 - self.mae_weight if secondary_weight is None else float(secondary_weight)
        )
        self.secondary = secondary

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        predictions = predictions.reshape(-1)
        targets = targets.reshape(-1).to(predictions.dtype)
        mae = F.l1_loss(predictions, targets)
        if self.secondary == "mse":
            secondary = F.mse_loss(predictions, targets)
        else:
            secondary = F.smooth_l1_loss(predictions, targets)
        return self.mae_weight * mae + self.secondary_weight * secondary
