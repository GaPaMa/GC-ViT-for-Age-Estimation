#!/usr/bin/env python
"""Train a GC-ViT age regressor from a CSV dataset index."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm import tqdm

from gcvit_age.data import FaceAgeDataset
from gcvit_age.losses import CompositeRegressionLoss
from gcvit_age.metrics import regression_metrics
from gcvit_age.model import GCViTAgeEstimator, load_checkpoint


def read_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    predictions, targets = [], []
    for images, ages, _ in loader:
        predictions.append(model(images.to(device)).cpu())
        targets.append(ages)
    return regression_metrics(torch.cat(predictions), torch.cat(targets))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--output", default="runs/gcvit")
    parser.add_argument("--resume")
    args = parser.parse_args()

    config = read_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_cfg = config["model"]
    model = GCViTAgeEstimator(**model_cfg).to(device)
    if args.resume:
        load_checkpoint(model, args.resume, map_location=device)

    train_cfg = config["training"]
    train_set = FaceAgeDataset(args.index, args.data_root, "train", model_cfg["img_size"], training=True)
    val_set = FaceAgeDataset(args.index, args.data_root, "val", model_cfg["img_size"], training=False)
    train_loader = DataLoader(train_set, batch_size=train_cfg["batch_size"], shuffle=True, num_workers=train_cfg["workers"], pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=train_cfg["batch_size"], shuffle=False, num_workers=train_cfg["workers"], pin_memory=True)

    loss_cfg = config["loss"]
    criterion = CompositeRegressionLoss(**loss_cfg)
    optimizer = torch.optim.AdamW(
        model.parameter_groups(
            backbone_lr=train_cfg["backbone_lr"],
            head_lr=train_cfg["head_lr"],
            weight_decay=train_cfg["weight_decay"],
        )
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_cfg["epochs"])

    best_mae = float("inf")
    history = []
    for epoch in range(1, train_cfg["epochs"] + 1):
        model.train()
        progress = tqdm(train_loader, desc=f"epoch {epoch:03d}")
        for images, ages, _ in progress:
            images, ages = images.to(device), ages.to(device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(images)
            loss = criterion(predictions, ages)
            loss.backward()
            clip_grad_norm_(model.parameters(), train_cfg.get("gradient_clip", 1.0))
            optimizer.step()
            progress.set_postfix(loss=f"{loss.item():.4f}")
        scheduler.step()

        metrics = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, **metrics})
        print(json.dumps(history[-1]))
        if metrics["mae"] < best_mae:
            best_mae = metrics["mae"]
            torch.save(
                {"epoch": epoch, "model_state_dict": model.state_dict(), "metrics": metrics, "config": config},
                output_dir / "best.pth",
            )

    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
