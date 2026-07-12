"""GC-ViT backbone with a lightweight facial-age regression head."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from torch import nn
import timm


def _resolve_variant(variant: str | None) -> str:
    """Accept both the timm name and the common ``gc_vit_*`` spelling."""
    if not variant:
        return "gcvit_small"
    variant = variant.lower()
    if variant.startswith("gc_vit_"):
        variant = variant.replace("gc_vit_", "gcvit_", 1)
    return variant


class GCViTAgeEstimator(nn.Module):
    """GC-ViT feature encoder followed by global pooling and an MLP regressor.

    The published experiments use ``gcvit_small`` at 224 x 224 resolution.
    ``center_dim`` is retained for compatibility with checkpoints produced by
    the authors' training framework; it does not alter the scalar age output.
    """

    def __init__(
        self,
        variant: str = "gcvit_small",
        img_size: int = 224,
        hidden_dims: Sequence[int] = (32,),
        pretrained: bool = True,
        in_chans: int = 3,
        center_dim: int = 224,
    ) -> None:
        super().__init__()
        self.variant = _resolve_variant(variant)
        self.img_size = int(img_size)
        self.in_chans = int(in_chans)

        self.backbone = timm.create_model(
            self.variant,
            pretrained=pretrained,
            features_only=True,
            out_indices=(3,),
            in_chans=self.in_chans,
            img_size=self.img_size,
        )
        feature_dim = self.backbone.feature_info.channels()[-1]

        layers: list[nn.Module] = []
        current_dim = feature_dim
        for hidden_dim in hidden_dims:
            layers.extend((nn.Linear(current_dim, int(hidden_dim)), nn.ReLU(inplace=True)))
            current_dim = int(hidden_dim)
        layers.append(nn.Linear(current_dim, 1))

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.regression_head = nn.Sequential(*layers)
        self.center_proj = nn.Linear(feature_dim, int(center_dim))

    def forward_features(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(images)
        feature_map = features[-1] if isinstance(features, (list, tuple)) else features
        pooled = self.pool(feature_map).flatten(1)
        return feature_map, pooled

    def forward(
        self,
        images: torch.Tensor,
        return_center_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        _, pooled = self.forward_features(images)
        ages = self.regression_head(pooled).squeeze(-1)
        if return_center_features:
            return ages, self.center_proj(pooled)
        return ages

    def parameter_groups(
        self,
        backbone_lr: float = 1e-4,
        head_lr: float = 3e-4,
        weight_decay: float = 0.05,
    ) -> list[dict]:
        """Return two AdamW parameter groups for backbone and new layers."""
        return [
            {
                "params": self.backbone.parameters(),
                "lr": backbone_lr,
                "weight_decay": weight_decay,
            },
            {
                "params": list(self.regression_head.parameters())
                + list(self.center_proj.parameters()),
                "lr": head_lr,
                "weight_decay": weight_decay,
            },
        ]


def load_checkpoint(
    model: nn.Module,
    checkpoint: str | Path,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> dict:
    """Load author-framework, DDP, or plain PyTorch state dictionaries."""
    payload = torch.load(Path(checkpoint), map_location=map_location)
    state_dict = payload.get("model_state_dict", payload.get("state_dict", payload))
    state_dict = {
        key.removeprefix("module."): value for key, value in state_dict.items()
    }
    model.load_state_dict(state_dict, strict=strict)
    return payload if isinstance(payload, dict) else {"state_dict": state_dict}
