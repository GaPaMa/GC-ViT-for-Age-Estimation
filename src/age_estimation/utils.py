"""Backwards-compatible public imports used by the training entry point."""

from .configs import Configs, parse_configs, read_config
from .trainer import AgeEstimationTrainer

__all__ = ["AgeEstimationTrainer", "Configs", "parse_configs", "read_config"]
