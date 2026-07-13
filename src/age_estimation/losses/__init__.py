"""Loss registrations."""

from .center_loss import RegressionCenterLoss
from .multi_loss import MultiLoss, RaloMultiTaskLoss

__all__ = ["MultiLoss", "RaloMultiTaskLoss", "RegressionCenterLoss"]
