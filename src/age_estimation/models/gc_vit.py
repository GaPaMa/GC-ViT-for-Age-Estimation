import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from age_estimation.registry import MODELS

def _resolve_variant(v: str | None) -> str:
    # Accept both "gcvit_tiny" (timm) and "gc_vit_tiny" (typo)
    if not v:
        return "gcvit_tiny"
    v = v.lower()
    if v.startswith("gc_vit_"):
        v = v.replace("gc_vit_", "gcvit_")
    return v


@MODELS.register('gc_vit')
class GCViTModel(nn.Module):
    def __init__(
        self,
        variant: str = 'gcvit_small',
        img_size: int = 224,                 # train resolution
        output_layers = [32, 1],             # MLP head widths (last is out_dim)
        center_dim: int = 224,               # for CenterLoss features
        pretrained: bool = True,
        in_chans: int = 3,
        **kwargs
    ):
        super().__init__()
        # --- build backbone at TRAIN size in features_only mode ---
        self.model_name = _resolve_variant(variant)
        self.in_chans = int(in_chans)
        self.train_resolution = img_size
        self._current_img_size = img_size
        self._eval_backbone = None
        self._eval_backbone_res = None

        # Important: features_only=True gives you last-stage feature MAP [B,C,H/32,W/32]
        self.backbone = timm.create_model(
            self.model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(3,),
            in_chans=self.in_chans,
            img_size=self.train_resolution,   # makes GCViT bake shapes for 224
        )

        # Infer feature dim from timm FeatureInfo
        in_features = self.backbone.feature_info.channels()[-1]

        # --- tiny regression head (output_layers) ---
        head = []
        d = in_features
        for i, out_features in enumerate(output_layers):
            head.append(nn.Linear(d, out_features))
            if i < len(output_layers) - 1:
                head.append(nn.ReLU(inplace=True))
            d = out_features
        self.regression_head = nn.Sequential(*head)

        # --- projection for CenterLoss feature (fixed 224 by default) ---
        self.center_proj = nn.Linear(in_features, center_dim)

        # pooling for [B,C,H,W] → [B,C]
        self.pool = nn.AdaptiveAvgPool2d(1)

    # --- helper: interpolate rel-pos bias tables to new size ---
    @staticmethod
    def _resize_rel_pos_bias(old_sd: dict, new_sd: dict) -> dict:
        out = {}
        for k, v in old_sd.items():
            if k not in new_sd:
                continue
            tgt = new_sd[k]
            if v.shape == tgt.shape:
                out[k] = v
                continue
            # interpolate only the bias tables that depend on spatial grid
            if "relative_position_bias_table" in k and v.dim() == 2 and tgt.dim() == 2:
                L_old, nH_old = v.shape
                L_new, nH_new = tgt.shape
                s_old = int(math.sqrt(L_old))
                s_new = int(math.sqrt(L_new))
                if s_old * s_old == L_old and s_new * s_new == L_new and nH_old == nH_new:
                    bias = v.transpose(0, 1).reshape(nH_old, s_old, s_old).unsqueeze(0)  # [1,nH,s_old,s_old]
                    bias = F.interpolate(bias, size=(s_new, s_new), mode="bicubic", align_corners=False)
                    bias = bias.squeeze(0).reshape(nH_old, L_new).transpose(0, 1).contiguous()  # [L_new,nH]
                    out[k] = bias
                    continue
            # skip any other mismatched shapes
        return out

    def _build_eval_backbone(self, new_img_size: int, device: torch.device):
        """Rebuild GCViT at a new input size and load compatible weights."""
        bb_new = timm.create_model(
            self.model_name,
            pretrained=False,
            features_only=True,
            out_indices=(3,),
            in_chans=self.in_chans,
            img_size=new_img_size,
        )
        # copy matching weights + interpolated bias tables
        old_sd = self.backbone.state_dict()
        new_sd = bb_new.state_dict()
        to_load = self._resize_rel_pos_bias(old_sd, new_sd)
        bb_new.load_state_dict(to_load, strict=False)

        bb_new.to(device)
        bb_new.train(self.training)
        self._eval_backbone = bb_new
        self._eval_backbone_res = new_img_size
        self._current_img_size = new_img_size

    def _backbone_forward(self, x: torch.Tensor) -> torch.Tensor:
        # If EVAL and input size differs from train size, rebuild once on this size
        if not self.training:
            h, w = x.shape[-2], x.shape[-1]
            if h == w and h != self._current_img_size:
                self._build_eval_backbone(h, x.device)

        bb = self._eval_backbone if (not self.training and self._eval_backbone is not None) else self.backbone
        feats = bb(x)                        # timm features_only -> List[Tensor]
        feat_map = feats[-1] if isinstance(feats, (list, tuple)) else feats
        return feat_map                      # [B, C, H', W']

    def forward(self, x: torch.Tensor):
        feat_map = self._backbone_forward(x)                     # [B, C, H', W']
        pooled = self.pool(feat_map).flatten(1)                  # [B, C]
        out = self.regression_head(pooled)                       # [B, out_dim]
        center_feat = self.center_proj(pooled)                   # [B, center_dim]
        return out, center_feat

    def cleanup_eval_backbone(self):
        self._eval_backbone = None
        self._eval_backbone_res = None
        # optional: keep current_img_size at train size to force rebuild next eval
        self._current_img_size = self.train_resolution
        torch.cuda.empty_cache()

    # --- two-tier LR, matching your trainer_new.py usage ---
    def param_groups(self, lr_low=1e-4, lr_high=3e-4, wd=0.05):
        low = list(self.backbone.parameters())                          # pretrained backbone
        high = list(self.regression_head.parameters()) + list(self.center_proj.parameters())  # new layers
        # include eval backbone if it exists (it’s not trained, but safe)
        if self._eval_backbone is not None:
            low += list(self._eval_backbone.parameters())
        return [
            {"params": low,  "lr": lr_low,  "weight_decay": wd},
            {"params": high, "lr": lr_high, "weight_decay": wd},
        ]
    
# @MODELS.register('gc_vit')
# class GCViTModel(nn.Module):
#     """
#     GCViT wrapper that outputs:
#       - out: [B, out_dim]  (default out_dim=1 via head [32,1])
#       - center_feat: [B, center_dim] (default 224) for CenterLoss

#     Config keys (example):
#       model = dict(
#           type="gc_vit",
#           variant="gcvit_tiny",    # or "gcvit_small", "gcvit_base"
#           pretrained=True,
#           output_layers=[32, 1],
#           center_dim=224
#       )
#     """
#     def __init__(
#         self,
#         variant: str = "gcvit_tiny",
#         pretrained: bool = True,
#         output_layers = [32, 1],
#         center_dim: int = 224,
#         **kwargs,
#     ):
#         super().__init__()
#         name = _resolve_variant(kwargs.get("variant", variant))

#         # Build backbone without classifier/global_pool to get feature map NCHW
#         # (timm GCViT returns [B, C, H, W] when num_classes=0 and global_pool='')
#         self.backbone = timm.create_model(
#             name, pretrained=pretrained, num_classes=0, global_pool=''
#         )

#         # Infer channel dim of final stage
#         in_features = getattr(self.backbone, "num_features", None)
#         if in_features is None:
#             if hasattr(self.backbone, "feature_info"):
#                 in_features = self.backbone.feature_info.channels()[-1]
#             else:
#                 raise RuntimeError("Cannot infer GCViT feature dim; update wrapper to your timm version.")

#         self.pool = nn.AdaptiveAvgPool2d(1)   # GAP → [B, C, 1, 1]
#         self.flatten = nn.Flatten()           # → [B, C]

#         # Small MLP head for regression (default [32, 1])
#         head = []
#         cur = in_features
#         for i, out_f in enumerate(output_layers):
#             head.append(nn.Linear(cur, out_f))
#             if i < len(output_layers) - 1:
#                 head.append(nn.ReLU(inplace=True))
#             cur = out_f
#         self.head = nn.Sequential(*head)

#         # Fixed-dim projection for CenterLoss
#         self.center_proj = nn.Linear(in_features, center_dim)

#         # For trainers that try to guess center dim, expose attr if you want
#         self.center_dim = center_dim

#     def forward(self, x: torch.Tensor):
#         feat_map = self.backbone(x)                # [B, C, H, W]
#         pooled = self.pool(feat_map).flatten(1)    # [B, C]
#         out = self.head(pooled)                    # [B, out_dim]
#         center_feat = self.center_proj(pooled)     # [B, center_dim] (e.g., 224)
#         return out, center_feat

#     # Optional: two-tier LR (lower for backbone, higher for heads)
#     def param_groups(self, lr_low=1e-4, lr_high=3e-4, wd=0.05):
#         low = list(self.backbone.parameters())
#         high = list(self.head.parameters()) + list(self.center_proj.parameters())
#         return [
#             {"params": low,  "lr": lr_low,  "weight_decay": wd},
#             {"params": high, "lr": lr_high, "weight_decay": wd},
#         ]
