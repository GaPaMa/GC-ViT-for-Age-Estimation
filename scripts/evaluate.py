#!/usr/bin/env python
"""Evaluate an author-framework checkpoint on a configured split."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from age_estimation.configs import Configs, read_config
from age_estimation.registry import DATASETS, METRICS, MODELS


def _load_model_state(model: torch.nn.Module, checkpoint: str) -> None:
    payload = torch.load(checkpoint, map_location="cpu")
    if isinstance(payload, Mapping):
        state = payload.get("model_state_dict", payload.get("state_dict", payload.get("model", payload)))
    else:
        state = payload
    if not isinstance(state, Mapping):
        raise TypeError("Checkpoint does not contain a state dictionary")

    model_state = model.state_dict()
    transforms = (
        lambda key: key,
        lambda key: key.removeprefix("module."),
        lambda key: key.removeprefix("model."),
        lambda key: key.removeprefix("module.").removeprefix("model."),
    )
    candidates = [{transform(key): value for key, value in state.items()} for transform in transforms]
    best = max(candidates, key=lambda item: sum(key in model_state and model_state[key].shape == value.shape for key, value in item.items()))
    compatible = {key: value for key, value in best.items() if key in model_state and model_state[key].shape == value.shape}
    if not compatible:
        raise RuntimeError("No checkpoint tensors match the configured model")
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    print(f"Loaded {len(compatible)} tensors; missing={len(missing)}, unexpected={len(unexpected)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("valid", "test"), default="test")
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--num_workers", type=int)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    configs = Configs(read_config(args.config_file))
    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    model_config = configs.model.to_dict()
    model_config["pretrained"] = False
    model = MODELS.build(model_config)
    _load_model_state(model, args.checkpoint)
    model.to(device).eval()

    dataset_config = configs.test_dataset if args.split == "test" else configs.valid_dataset
    dataset = DATASETS.build(dataset_config.to_dict())
    batch_size = args.batch_size or configs.trainer.get("test_batch_size", configs.trainer.batch_size)
    num_workers = args.num_workers if args.num_workers is not None else configs.trainer.get("num_workers", 4)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    predictions, targets = [], []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc=f"Evaluating {args.split}"):
            output = model(images.to(device))
            output = output[0] if isinstance(output, (tuple, list)) else output
            predictions.append(output.detach().cpu())
            targets.append(labels.detach().cpu())

    metric_fn = METRICS.build(configs.trainer.metrics.to_dict())
    values = metric_fn(torch.cat(predictions), torch.cat(targets))
    serializable = {key: float(value.item() if torch.is_tensor(value) else value) for key, value in values.items()}
    print(json.dumps(serializable, indent=2))


if __name__ == "__main__":
    main()
