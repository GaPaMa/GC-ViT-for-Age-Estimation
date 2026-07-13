#!/usr/bin/env python
"""Optional GC-ViT Grad-CAM visualisation for qualitative analysis."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from age_estimation.configs import Configs, read_config
from age_estimation.registry import DATASETS, MODELS
from evaluate import _load_model_state


class RegressionWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        output = self.model(images)
        return output[0] if isinstance(output, (tuple, list)) else output


class ScalarAgeTarget:
    def __call__(self, model_output: torch.Tensor) -> torch.Tensor:
        return model_output.reshape(-1)[0]


def find_target_layer(model: torch.nn.Module) -> torch.nn.Module:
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
    if isinstance(tensor, (list, tuple)):
        tensor = tensor[0]
    if tensor.ndim == 4:
        if tensor.shape[1] == tensor.shape[2] and tensor.shape[-1] > tensor.shape[1]:
            return tensor.permute(0, 3, 1, 2)
        return tensor
    if tensor.ndim != 3:
        raise ValueError(f"Expected 3D or 4D activations, got {tuple(tensor.shape)}")
    batch, tokens, channels = tensor.shape
    side = math.isqrt(tokens)
    if side * side != tokens:
        tokens -= 1
        side = math.isqrt(tokens)
        if side * side != tokens:
            raise ValueError("Cannot infer a square activation map")
        tensor = tensor[:, 1:, :]
    return tensor.reshape(batch, side, side, channels).permute(0, 3, 1, 2)


def denormalize(image: torch.Tensor) -> np.ndarray:
    mean = torch.tensor((0.485, 0.456, 0.406), dtype=image.dtype).view(3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), dtype=image.dtype).view(3, 1, 1)
    return (image.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy().astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--max_samples", type=int, default=32)
    parser.add_argument("--output", default="outputs/gradcam")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    configs = Configs(read_config(args.config_file))
    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    model_config = configs.model.to_dict()
    model_config["pretrained"] = False
    base_model = MODELS.build(model_config)
    _load_model_state(base_model, args.checkpoint)
    base_model.to(device).eval()
    model = RegressionWrapper(base_model)
    dataset = DATASETS.build(configs.test_dataset.to_dict())
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    with GradCAM(
        model=model,
        target_layers=[find_target_layer(base_model)],
        reshape_transform=reshape_transform,
    ) as cam:
        for index in range(min(args.max_samples, len(dataset))):
            image, age = dataset[index]
            input_tensor = image.unsqueeze(0).to(device)
            heatmap = cam(input_tensor=input_tensor, targets=[ScalarAgeTarget()])[0]
            overlay = show_cam_on_image(denormalize(image), heatmap, use_rgb=True)
            prediction = float(model(input_tensor).reshape(-1)[0].item())
            filename = output_dir / f"{index:04d}_true-{age.item():.0f}_pred-{prediction:.1f}.png"
            plt.imsave(filename, overlay)
            print(f"saved {filename}")


if __name__ == "__main__":
    main()
