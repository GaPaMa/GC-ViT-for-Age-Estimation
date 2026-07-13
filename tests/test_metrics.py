import torch

from age_estimation.metrics import regression_metrics


def test_regression_metrics():
    values = regression_metrics(
        torch.tensor([10.0, 20.0, 30.0]),
        torch.tensor([12.0, 20.0, 27.0]),
    )
    assert abs(values["mae"].item() - (5.0 / 3.0)) < 1e-6
    assert values["cs_5"].item() == 100.0
    assert values["cs_10"].item() == 100.0
