#!/usr/bin/env python
"""Evaluate a GC-ViT checkpoint with MAE, Pearson correlation, and CS metrics."""

from __future__ import annotations

import argparse
import json

import torch
import yaml
from torch.utils.data import DataLoader

from gcvit_age.data import FaceAgeDataset
from gcvit_age.metrics import regression_metrics
from gcvit_age.model import GCViTAgeEstimator, load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    model = GCViTAgeEstimator(**config["model"]).to(device)
    load_checkpoint(model, args.checkpoint, map_location=device)
    model.eval()

    dataset = FaceAgeDataset(args.index, args.data_root, args.split, config["model"]["img_size"], training=False)
    loader = DataLoader(dataset, batch_size=config["training"]["batch_size"], shuffle=False, num_workers=config["training"]["workers"])
    predictions, targets = [], []
    with torch.no_grad():
        for images, ages, _ in loader:
            predictions.append(model(images.to(device)).cpu())
            targets.append(ages)
    print(json.dumps(regression_metrics(torch.cat(predictions), torch.cat(targets)), indent=2))


if __name__ == "__main__":
    main()
