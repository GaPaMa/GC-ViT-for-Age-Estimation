"""Optional center loss retained for compatibility with author configurations."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class RegressionCenterLoss(nn.Module):
    """Pull embeddings toward a learnable center for the nearest integer age."""

    def __init__(self, feat_dim: int = 224, min_age: int = 0, max_age: int = 120):
        super().__init__()
        if max_age < min_age:
            raise ValueError("max_age must be greater than or equal to min_age")
        self.min_age = int(min_age)
        self.max_age = int(max_age)
        self.centers = nn.Parameter(torch.randn(self.max_age - self.min_age + 1, feat_dim))

    def forward(self, features: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2:
            raise ValueError(f"Expected features shaped [B, C], got {tuple(features.shape)}")
        indices = targets.reshape(-1).round().long().clamp(self.min_age, self.max_age)
        indices = indices - self.min_age
        return F.mse_loss(features, self.centers[indices])
