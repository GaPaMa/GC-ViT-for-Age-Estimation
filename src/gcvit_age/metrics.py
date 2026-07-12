"""Metrics reported by the GC-ViT facial-age paper."""

from __future__ import annotations

import torch


def regression_metrics(predictions: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    predictions = predictions.detach().float().reshape(-1).cpu()
    targets = targets.detach().float().reshape(-1).cpu()
    if predictions.numel() != targets.numel() or predictions.numel() == 0:
        raise ValueError("predictions and targets must be non-empty and equally sized")

    errors = (predictions - targets).abs()
    pred_centered = predictions - predictions.mean()
    target_centered = targets - targets.mean()
    denominator = pred_centered.norm() * target_centered.norm()
    pearson = (pred_centered @ target_centered / denominator).item() if denominator > 0 else float("nan")
    return {
        "mae": errors.mean().item(),
        "pearson": pearson,
        "cs@5": (errors <= 5).float().mean().mul(100).item(),
        "cs@10": (errors <= 10).float().mean().mul(100).item(),
    }
