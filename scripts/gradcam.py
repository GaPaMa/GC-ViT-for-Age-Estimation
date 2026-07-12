#!/usr/bin/env python
"""Generate GC-ViT Grad-CAM overlays for indexed test images."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from gcvit_age.data import FaceAgeDataset
from gcvit_age.model import GCViTAgeEstimator, load_checkpoint


class ScalarAgeTarget:
    """Use the scalar predicted age as the Grad-CAM target."""

    def __call__(self, model_output: torch.Tensor) -> torch.Tensor:
        return model_output.reshape(-1)[0]


def find_target_layer(model: GCViTAgeEstimator):
    """Find the deepest GC-ViT block without relying on another model's names."""
    candidates = []
    for name, module in model.backbone.named_modules():
        lowered = name.lower()
        if "block" in lowered and any(token in lowered for token in ("stage", "stages")):
            candidates.append((name, module))
    if not candidates:
        raise RuntimeError("Could not locate a GC-ViT stage block in this timm version")
    name, layer = candidates[-1]
    print(f"Grad-CAM target layer: backbone.{name}")
    return layer


def reshape_transform(tensor: torch.Tensor) -> torch.Tensor:
    """Convert GC-ViT block outputs to the NCHW layout expected by Grad-CAM."""
    if isinstance(tensor, (list, tuple)):
        tensor = tensor[0]
    if tensor.ndim == 4:
        # GC-ViT implementations may expose either NCHW or NHWC stage tensors.
        if tensor.shape[-1] > tensor.shape[1] and tensor.shape[1] == tensor.shape[2]:
            return tensor.permute(0, 3, 1, 2)
        return tensor
    if tensor.ndim != 3:
        raise ValueError(f"Expected a 3D or 4D activation tensor, got {tuple(tensor.shape)}")

    batch, tokens, channels = tensor.shape
    side = math.isqrt(tokens)
    if side * side != tokens:
        tokens -= 1
        side = math.isqrt(tokens)
        if side * side != tokens:
            raise ValueError("Cannot infer a square feature map from the activation tokens")
        tensor = tensor[:, 1:, :]
    return tensor.reshape(batch, side, side, channels).permute(0, 3, 1, 2)


def denormalize(image: torch.Tensor) -> np.ndarray:
    mean = torch.tensor((0.485, 0.456, 0.406), device=image.device).view(3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=image.device).view(3, 1, 1)
    return (image * std + mean).clamp(0, 1).permute(1, 2, 0).cpu().numpy().astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-samples", type=int, default=32)
    parser.add_argument("--output", default="outputs/gradcam")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    model = GCViTAgeEstimator(**config["model"]).to(device)
    load_checkpoint(model, args.checkpoint, map_location=device)
    model.eval()
    dataset = FaceAgeDataset(args.index, args.data_root, args.split, config["model"]["img_size"], training=False)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    target_layer = find_target_layer(model)
    with GradCAM(model=model, target_layers=[target_layer], reshape_transform=reshape_transform) as cam:
        for index in range(min(args.max_samples, len(dataset))):
            image, age, path = dataset[index]
            input_tensor = image.unsqueeze(0).to(device)
            heatmap = cam(input_tensor=input_tensor, targets=[ScalarAgeTarget()])[0]
            overlay = show_cam_on_image(denormalize(image), heatmap, use_rgb=True)
            prediction = model(input_tensor).item()
            filename = output_dir / f"{index:04d}_true-{age.item():.0f}_pred-{prediction:.1f}.png"
            plt.imsave(filename, overlay)
            print(f"saved {filename} ({path})")


if __name__ == "__main__":
    main()
