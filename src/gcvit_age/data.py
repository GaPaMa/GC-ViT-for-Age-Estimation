"""CSV-indexed datasets for licensed facial-age corpora."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def build_transform(image_size: int = 224, training: bool = False):
    operations = [transforms.Resize((image_size, image_size))]
    if training:
        operations.extend(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
                transforms.RandomApply([transforms.GaussianBlur(3)], p=0.15),
            ]
        )
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    if training:
        operations.append(transforms.RandomErasing(p=0.15))
    return transforms.Compose(operations)


class FaceAgeDataset(Dataset):
    """Load images from an index with ``path``, ``age``, and ``split`` columns."""

    def __init__(
        self,
        index_csv: str | Path,
        data_root: str | Path,
        split: str,
        image_size: int = 224,
        training: bool = False,
    ) -> None:
        self.data_root = Path(data_root)
        frame = pd.read_csv(index_csv)
        required = {"path", "age", "split"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Index is missing columns: {sorted(missing)}")
        self.frame = frame[frame["split"].astype(str).str.lower() == split.lower()].reset_index(drop=True)
        if self.frame.empty:
            raise ValueError(f"No rows found for split '{split}'")
        self.transform = build_transform(image_size=image_size, training=training)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        path = self.data_root / str(row["path"])
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, torch.tensor(float(row["age"]), dtype=torch.float32), str(path)
