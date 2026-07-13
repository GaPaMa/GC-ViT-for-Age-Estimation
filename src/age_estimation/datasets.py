"""Dataset adapter for the split files used by the author training stack."""

from __future__ import annotations

import json
import pickle
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .data import get_transform
from .face_region_replace import FaceRegionReplacer
from .registry import DATASETS


_PATH_KEYS = ("path", "image_path", "image", "file", "filename")
_AGE_KEYS = ("age", "label", "target")


def _first_value(record: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in record:
            return record[key]
    raise KeyError(f"Record must contain one of: {', '.join(keys)}")


@DATASETS.register("pkl_dataset")
class PklAgeDataset(Dataset):
    """Load a facial-age split and apply standard augmentation plus ARR.

    ``index_file`` may be CSV, JSON, pickle, or JSONL. When it is omitted,
    common ``<root>/<dataset>/<split>.pkl`` naming patterns are searched.
    Records may be dictionaries with path/age fields or ``(image, age)`` pairs.
    """

    def __init__(
        self,
        path: str,
        dataset: str | None = None,
        subset: str = "Train",
        transform: list[dict[str, Any]] | None = None,
        region_replace: dict[str, Any] | None = None,
        index_file: str | None = None,
    ) -> None:
        self.root = Path(path).expanduser()
        self.dataset_name = dataset
        self.subset = subset
        self.training = subset.lower() in {"train", "training"}
        self.transform = get_transform(transform or [])
        self.records = self._load_records(index_file)
        if not self.records:
            raise ValueError(f"No records found for subset {subset!r}")

        self._ages = np.asarray([self._record_age(record) for record in self.records], dtype=np.float32)
        arr_cfg = dict(region_replace or {})
        enabled = bool(arr_cfg.pop("enabled", False)) and self.training
        self.region_replacer = None
        if enabled:
            self.region_replacer = FaceRegionReplacer(
                donor_sampler=self._sample_donor,
                **arr_cfg,
            )

    def _candidate_index_files(self) -> list[Path]:
        base = self.root / self.dataset_name if self.dataset_name else self.root
        split = self.subset
        dataset = self.dataset_name or ""
        candidates = [
            base / f"{split}.pkl",
            base / f"{split.lower()}.pkl",
            base / f"{split}.pickle",
            base / f"{split}.csv",
            base / f"{split}.json",
        ]
        if dataset:
            candidates.extend(
                [
                    self.root / f"{dataset}_{split}.pkl",
                    self.root / f"{dataset}_{split.lower()}.pkl",
                    self.root / f"{dataset}_{split}.csv",
                ]
            )
        return candidates

    def _load_records(self, index_file: str | None) -> list[Any]:
        if index_file:
            index_path = Path(index_file).expanduser()
            if not index_path.is_absolute():
                index_path = self.root / index_path
        elif self.root.is_file():
            index_path = self.root
        else:
            index_path = next((candidate for candidate in self._candidate_index_files() if candidate.exists()), None)
            if index_path is None:
                tried = "\n  ".join(str(path) for path in self._candidate_index_files())
                raise FileNotFoundError(f"Could not find a split index. Tried:\n  {tried}")

        suffix = index_path.suffix.lower()
        if suffix == ".csv":
            payload: Any = pd.read_csv(index_path)
        elif suffix in {".json", ".jsonl"}:
            if suffix == ".jsonl":
                payload = [json.loads(line) for line in index_path.read_text().splitlines() if line.strip()]
            else:
                payload = json.loads(index_path.read_text())
        else:
            with index_path.open("rb") as handle:
                payload = pickle.load(handle)

        if isinstance(payload, pd.DataFrame):
            frame = payload
            if "split" in frame.columns:
                frame = frame[frame["split"].astype(str).str.lower() == self.subset.lower()]
            return frame.to_dict("records")
        if isinstance(payload, dict):
            for key in (self.subset, self.subset.lower(), "records", "data", "samples"):
                if key in payload:
                    payload = payload[key]
                    break
            else:
                if any(key in payload for key in _PATH_KEYS):
                    payload = [payload]
                elif "paths" in payload and any(key in payload for key in _AGE_KEYS):
                    ages = _first_value(payload, _AGE_KEYS)
                    payload = list(zip(payload["paths"], ages))
        if isinstance(payload, tuple) and len(payload) == 2:
            first, second = payload
            if hasattr(first, "__len__") and hasattr(second, "__len__") and len(first) == len(second):
                payload = list(zip(first, second))
        if not isinstance(payload, (list, tuple)):
            raise TypeError(f"Unsupported index payload type: {type(payload).__name__}")
        return list(payload)

    def _record_parts(self, record: Any) -> tuple[Any, float]:
        if isinstance(record, dict):
            return _first_value(record, _PATH_KEYS), float(_first_value(record, _AGE_KEYS))
        if isinstance(record, (list, tuple)) and len(record) >= 2:
            return record[0], float(record[1])
        raise TypeError("Each record must be a mapping or an (image, age) pair")

    def _record_age(self, record: Any) -> float:
        return self._record_parts(record)[1]

    def _resolve_image_path(self, value: str | Path) -> Path:
        value = Path(value).expanduser()
        if value.is_absolute():
            return value
        candidates = []
        if self.dataset_name:
            candidates.append(self.root / self.dataset_name / value)
        candidates.append(self.root / value)
        return next((candidate for candidate in candidates if candidate.exists()), candidates[0])

    def _load_rgb(self, value: Any) -> np.ndarray:
        if isinstance(value, np.ndarray):
            image = value
            if image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f"Expected an HxWx3 image array, got {image.shape}")
            return image.astype(np.uint8, copy=False)
        image_path = self._resolve_image_path(value)
        encoded = np.fromfile(image_path, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not decode image: {image_path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def _sample_donor(self, age: float, tolerance: int) -> tuple[np.ndarray, float]:
        candidates = np.flatnonzero(np.abs(self._ages - float(age)) <= float(tolerance))
        donor_index = int(random.choice(candidates.tolist())) if candidates.size else random.randrange(len(self.records))
        donor_value, donor_age = self._record_parts(self.records[donor_index])
        return self._load_rgb(donor_value), donor_age

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_value, age = self._record_parts(self.records[index])
        image = self._load_rgb(image_value)
        if self.region_replacer is not None:
            image, age = self.region_replacer(image, age)
        tensor = self.transform(image=image)["image"]
        return tensor, torch.tensor(age, dtype=torch.float32)


@DATASETS.register("csv_dataset")
def build_csv_dataset(**kwargs: Any) -> PklAgeDataset:
    """Alias for explicitly configured public CSV indices."""
    if "index_file" not in kwargs:
        raise ValueError("csv_dataset requires index_file")
    return PklAgeDataset(**kwargs)
