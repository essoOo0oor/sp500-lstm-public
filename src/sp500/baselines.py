"""Naive baselines evaluated on the same test window as the models."""
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from .metrics import rmse

log = logging.getLogger(__name__)


def compute_baselines(y_test, y_test_ret, base_test):
    """
    - Majority (direction): always predict the more frequent test-period direction
    - Naive (direction): this month's direction = last month's direction
    - Naive (price): next price = previous price (random walk)
    A model needs to beat these to claim any forecasting information.
    """
    rows = []

    if y_test_ret is not None:
        ret = np.asarray(y_test_ret)
        up_ratio = float((ret > 0).mean())
        majority_acc = max(up_ratio, 1 - up_ratio) * 100
        sign = np.sign(ret)
        naive_dir = float((sign[:-1] == sign[1:]).mean()) * 100
        # Column labels kept identical to v1 so existing CSV readers keep working.
        rows.append({"Baseline": "Majority(항상 다수클래스)", "RMSE": None, "MAE": None,
                     "DirectionAcc(%)": majority_acc})
        rows.append({"Baseline": "Naive(지난달 방향)", "RMSE": None, "MAE": None,
                     "DirectionAcc(%)": naive_dir})
        log.info("test up ratio %.1f%% -> majority accuracy %.1f%%", up_ratio * 100, majority_acc)
        log.info("naive (last month's direction) accuracy %.1f%%", naive_dir)

    naive_price = np.asarray(base_test)
    naive_rmse = rmse(y_test, naive_price)
    naive_mae = float(mean_absolute_error(y_test, naive_price))
    rows.append({"Baseline": "Naive(랜덤워크·직전가격)", "RMSE": naive_rmse, "MAE": naive_mae,
                 "DirectionAcc(%)": None})
    log.info("naive random walk RMSE %.1f / MAE %.1f", naive_rmse, naive_mae)

    return pd.DataFrame(rows)


def return_baselines(r_test, r_train):
    """Return-space baselines, all fixed before the test period (roadmap 2-2).

    HistMean       predict the training-period mean return every month
    RandomWalk     predict a zero return (next price = this price)
    TrainMajority  predict the training period's majority direction every month
                   (direction only; its return forecast is the HistMean value)
    """
    from .metrics import return_metrics

    r_test = np.asarray(r_test, dtype=float)
    mean = float(np.mean(r_train))
    rows = []
    for name, pred in [("HistMean", np.full_like(r_test, mean)),
                       ("RandomWalk", np.zeros_like(r_test))]:
        rows.append({"Model": name, **return_metrics(r_test, pred, mean)})
    rows[-1]["DirectionAcc(%)"] = np.nan   # a zero forecast has no direction
    rows[-1]["UpRatio(%)"] = np.nan

    up = float(np.mean(np.asarray(r_train) > 0)) >= 0.5
    majority = np.full_like(r_test, 1.0 if up else -1.0)
    rows.append({"Model": "TrainMajority(" + ("up" if up else "down") + ")",
                 "DirectionAcc(%)": float(np.mean(np.sign(r_test) == majority) * 100),
                 "UpRatio(%)": 100.0 if up else 0.0})
    return pd.DataFrame(rows)
