"""Evaluation metrics."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mape(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    denom = np.where(np.abs(y_true) < 1e-8, 1e-8, np.abs(y_true))
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)


def direction_accuracy(y_true, y_pred):
    """Share of months where the sign of the month-to-month change matches."""
    if len(y_true) < 2:
        return np.nan
    true_dir = np.sign(np.diff(y_true))
    pred_dir = np.sign(np.diff(y_pred))
    return float((true_dir == pred_dir).mean() * 100)


def calc_metrics(y_true, y_pred, y_true_ret=None, y_pred_ret=None):
    """MAE/RMSE/MAPE/R2 on prices. Direction accuracy on return signs when
    returns are given, otherwise on month-to-month price changes."""
    m = {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": rmse(y_true, y_pred),
        "MAPE(%)": mape(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
    }
    if y_true_ret is not None and y_pred_ret is not None:
        td = np.sign(np.asarray(y_true_ret))
        pdd = np.sign(np.asarray(y_pred_ret))
        m["DirectionAcc(%)"] = float((td == pdd).mean() * 100)
    else:
        m["DirectionAcc(%)"] = direction_accuracy(y_true, y_pred)
    return m


def return_metrics(r_true, r_pred, train_mean):
    """Return-based diagnostics (roadmap 2-1, 2-3).

    ReturnRMSE  RMSE in log-return units (not dominated by the high-price end of the sample)
    R2_OS       1 - SSE(model) / SSE(training-period mean); > 0 means the forecast beats
                the historical mean out of sample (Campbell & Thompson 2008)
    PredStd     std of predicted returns; near 0 means the model outputs a constant
    UpRatio     share of months predicted "up" (%)
    """
    r_true = np.asarray(r_true, dtype=float)
    r_pred = np.asarray(r_pred, dtype=float)
    sse_model = float(np.sum((r_true - r_pred) ** 2))
    sse_mean = float(np.sum((r_true - train_mean) ** 2))
    return {
        "ReturnRMSE": float(np.sqrt(np.mean((r_true - r_pred) ** 2))),
        "R2_OS(%)": (1 - sse_model / sse_mean) * 100,
        "PredStd": float(np.std(r_pred)),
        "UpRatio(%)": float(np.mean(r_pred > 0) * 100),
        "DirectionAcc(%)": float(np.mean(np.sign(r_true) == np.sign(r_pred)) * 100),
    }
