"""Metrics used by the author training and evaluation stack."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .registry import METRICS


def regression_metrics(predictions: torch.Tensor, targets: torch.Tensor) -> dict[str, torch.Tensor]:
    """Return MAE, Pearson correlation, CS@5, and CS@10."""
    predictions = predictions.detach().float().reshape(-1)
    targets = targets.detach().float().reshape(-1)
    if predictions.numel() == 0 or predictions.numel() != targets.numel():
        raise ValueError("predictions and targets must be non-empty and equally sized")

    errors = (predictions - targets).abs()
    pred_centered = predictions - predictions.mean()
    target_centered = targets - targets.mean()
    denominator = pred_centered.norm() * target_centered.norm()
    pearson = (
        pred_centered.dot(target_centered) / denominator
        if denominator.item() > 0
        else predictions.new_tensor(float("nan"))
    )
    return {
        "mae": errors.mean(),
        "pc": pearson,
        "cs_5": (errors <= 5).float().mean().mul(100),
        "cs_10": (errors <= 10).float().mean().mul(100),
    }


@METRICS.register("age_estimation_metrics")
class AgeEstimationMetrics:
    """Select the configured subset of paper metrics."""

    def __init__(self, metrics: Sequence[str] = ("mae", "pc", "cs_5", "cs_10")):
        self.metrics = tuple(metrics)
        supported = {"mae", "pc", "pearson", "cs_5", "cs@5", "cs_10", "cs@10"}
        unknown = set(self.metrics).difference(supported)
        if unknown:
            raise ValueError(f"Unsupported metrics: {sorted(unknown)}")

    def __call__(self, predictions: torch.Tensor, targets: torch.Tensor) -> dict[str, torch.Tensor]:
        values = regression_metrics(predictions, targets)
        aliases = {"pearson": "pc", "cs@5": "cs_5", "cs@10": "cs_10"}
        return {name: values[aliases.get(name, name)] for name in self.metrics}
