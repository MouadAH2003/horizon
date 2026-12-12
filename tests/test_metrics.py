import math

import numpy as np

from horizon import metrics

y = np.array([10.0, 12.0, 11.0])
yhat = np.array([11.0, 11.0, 11.0])


def test_point_metrics():
    assert metrics.mae(y, yhat) == 2 / 3
    assert math.isclose(metrics.rmse(y, yhat), math.sqrt(2 / 3))
    assert math.isclose(metrics.mape(y, yhat), (0.1 + 1 / 12) / 3 * 100)


def test_mase_scale_and_value():
    history = np.array([1.0, 2.0, 4.0, 7.0])
    assert metrics.mase_scale(history) == 2.0
    assert metrics.mase(y, yhat, 2.0) == 1 / 3


def test_coverage():
    assert metrics.coverage(y, y - 1, y + 1) == 100.0
    assert math.isclose(metrics.coverage(y, np.array([9, 13, 9]), np.array([11, 14, 12])), 200 / 3)


def test_directional_accuracy_skips_flat_forecasts():
    assert metrics.directional_accuracy(10.0, np.array([11.0, 9.0]), np.array([12.0, 12.0])) == 50.0
    assert math.isnan(metrics.directional_accuracy(10.0, np.array([11.0]), np.array([10.0])))
