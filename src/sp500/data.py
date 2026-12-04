"""Loading the raw snapshot and turning it into scaled train/val/test windows."""
import os
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from .config import ExperimentConfig


def load_raw_data(cfg: ExperimentConfig) -> pd.DataFrame:
    if not os.path.exists(cfg.raw_path):
        raise FileNotFoundError(
            f"Raw data not found: {cfg.raw_path}\n"
            "Run `python -m sp500 collect` first, or restore the snapshot with `git restore data/raw/`."
        )

    df = pd.read_csv(cfg.raw_path)
    if cfg.date_col in df.columns:
        df[cfg.date_col] = pd.to_datetime(df[cfg.date_col])
        df = df.set_index(cfg.date_col)
    else:
        df.iloc[:, 0] = pd.to_datetime(df.iloc[:, 0])
        df = df.set_index(df.columns[0])

    df = df.sort_index()
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)

    if cfg.target_col in df.columns:
        # Never let ffill invent target values: months where the target was not observed
        # are cut from the ends, and a gap inside the sample is an error.
        first, last = df[cfg.target_col].first_valid_index(), df[cfg.target_col].last_valid_index()
        if first is None:
            raise ValueError(f"target_col='{cfg.target_col}' has no observations")
        df = df.loc[first:last]
        if df[cfg.target_col].isna().any():
            missing = [d.strftime("%Y-%m") for d in df.index[df[cfg.target_col].isna()]]
            raise ValueError(f"target_col='{cfg.target_col}' is missing in {missing}; refusing to fill the target")

    if cfg.drop_cols:
        df = df.drop(columns=[c for c in cfg.drop_cols if c in df.columns])

    if cfg.fill == "ffill_bfill":
        # v1 behaviour: bfill() fills late-starting series with future values (roadmap 3-1).
        df = df.ffill().bfill().dropna(axis=0, how="any")
    elif cfg.fill == "ffill":
        # Carry the last known value forward only; the sample starts once every column exists.
        df = df.ffill().dropna(axis=0, how="any")
    else:
        raise ValueError(f"Unknown fill mode: {cfg.fill}")

    if cfg.target_col not in df.columns:
        raise ValueError(f"target_col='{cfg.target_col}' is not in the raw data. Columns: {list(df.columns)}")

    return df


# How each variable is made stationary (roadmap 3-3).
STATIONARY_KIND = {
    # prices, indices, money supply, price indices -> log returns
    "SP500": "logdiff", "NASDAQ": "logdiff", "CPI": "logdiff", "PPI": "logdiff", "M2": "logdiff",
    "CaseShiller": "logdiff", "Fed_Assets": "logdiff", "Gold": "logdiff", "WTI": "logdiff",
    "Silver": "logdiff", "GLD": "logdiff", "GDX": "logdiff", "DXY": "logdiff",
    # rates -> first differences
    "FedRate": "diff", "T10Y": "diff", "T2Y": "diff", "TIPS_10Y": "diff", "Unemployment": "diff",
    # volatility indices -> log level
    "VIX": "log", "OVX": "log",
}

# Months after the end of the reference month until the value is published (roadmap 3-4).
# FRED dates a monthly value by its reference month (CPI 2026-04 sits in the 2026-04 row but is
# released mid-May), so these columns are shifted forward before being used as inputs.
# This is an approximation: the values are FRED's latest revised ones (not the first release, which
# would need ALFRED vintages), and the real delay varies by month.
PUBLICATION_LAG = {"CPI": 1, "PPI": 1, "Unemployment": 1, "FedRate": 1, "M2": 1, "CaseShiller": 2}


def build_features(df: pd.DataFrame, cfg: ExperimentConfig) -> pd.DataFrame:
    """Input features for v2 settings: optional stationary transforms and publication lags.
    Rows with missing values (first difference, shifted lags) are dropped."""
    feats = df.copy()
    if cfg.transform == "stationary":
        for col in feats.columns:
            kind = STATIONARY_KIND.get(col)
            if kind is None:
                raise ValueError(f"No stationary transform defined for '{col}'")
            if kind == "logdiff":
                feats[col] = np.log(feats[col]).diff()
            elif kind == "diff":
                feats[col] = feats[col].diff()
            elif kind == "log":
                feats[col] = np.log(feats[col])
    elif cfg.transform not in (None, "none"):
        raise ValueError(f"Unknown transform: {cfg.transform}")
    if cfg.publication_lags:
        for col, lag in PUBLICATION_LAG.items():
            if col in feats.columns:
                feats[col] = feats[col].shift(lag)
    return feats.replace([np.inf, -np.inf], np.nan).dropna(axis=0, how="any")


def make_supervised_sequences(df: pd.DataFrame, cfg: ExperimentConfig, prices: pd.Series = None):
    """Window i uses rows [i-seq_len, i) as input and predicts the target at row i+horizon-1.

    `df` holds the input features. `prices` is the target price series; when omitted the
    target column of `df` is used (v1 behaviour, where inputs are raw levels).

    Returns X, y, target dates, base price (last input-month price, for price
    reconstruction), feature names and the target column index.
    """
    feature_cols = list(df.columns)
    target_idx = feature_cols.index(cfg.target_col)

    values = df[feature_cols].values.astype(np.float32)
    dates = df.index
    if prices is not None:
        price_values = prices.reindex(dates).to_numpy(dtype=np.float32)
        if np.isnan(price_values).any():
            raise ValueError("target prices missing for some feature dates")
    else:
        price_values = values[:, target_idx]

    X, y, y_dates, base = [], [], [], []
    for i in range(cfg.seq_len, len(values) - cfg.horizon + 1):
        X.append(values[i - cfg.seq_len:i])

        base_price = price_values[i - 1]
        target_price = price_values[i + cfg.horizon - 1]

        if cfg.predict_log_return:
            r = np.log(max(float(target_price), 1e-8) / max(float(base_price), 1e-8))
            y.append(r)
        else:
            y.append(target_price)

        base.append(base_price)
        y_dates.append(dates[i + cfg.horizon - 1])

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).reshape(-1, 1)
    base = np.asarray(base, dtype=np.float32).reshape(-1)
    y_dates = pd.to_datetime(y_dates)

    return X, y, y_dates, base, feature_cols, target_idx


def chronological_split(X, y, dates, base, cfg: ExperimentConfig):
    """Split by target date. v1 used ratios; v2 settings fix the boundaries by date so the
    test window stays 2021-05 to 2026-05 whatever the sample start."""
    n = len(X)
    if cfg.val_start and cfg.test_start:
        train_n = int((dates < pd.Timestamp(cfg.val_start)).sum())
        val_n = int((dates < pd.Timestamp(cfg.test_start)).sum()) - train_n
    else:
        test_n = int(n * cfg.test_ratio)
        val_n = int((n - test_n) * cfg.val_ratio)
        train_n = n - val_n - test_n

    return {
        "train": (X[:train_n], y[:train_n], dates[:train_n], base[:train_n]),
        "val": (X[train_n:train_n + val_n], y[train_n:train_n + val_n],
                dates[train_n:train_n + val_n], base[train_n:train_n + val_n]),
        "test": (X[train_n + val_n:], y[train_n + val_n:], dates[train_n + val_n:], base[train_n + val_n:]),
    }


def fit_scalers_and_transform(split_data, cfg: ExperimentConfig, save=True):
    """Fit x/y scalers on the training split only, then transform every split."""
    X_train, y_train, _, _ = split_data["train"]

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    _, _, n_features = X_train.shape
    x_scaler.fit(X_train.reshape(-1, n_features))
    y_scaler.fit(y_train)

    out = {}
    for key, (X, y, dates, base) in split_data.items():
        Xs = x_scaler.transform(X.reshape(-1, n_features)).reshape(X.shape).astype(np.float32)
        ys = y_scaler.transform(y).astype(np.float32)
        out[key] = (Xs, ys, dates, base)   # base price stays unscaled

    if save:
        os.makedirs(cfg.model_dir, exist_ok=True)
        joblib.dump(x_scaler, os.path.join(cfg.model_dir, "x_scaler.pkl"))
        joblib.dump(y_scaler, os.path.join(cfg.model_dir, "y_scaler.pkl"))
    return out, x_scaler, y_scaler


class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def make_loader(X, y, batch_size, shuffle=False, generator=None):
    return DataLoader(TimeSeriesDataset(X, y), batch_size=batch_size, shuffle=shuffle, generator=generator)


@dataclass
class Prepared:
    """Everything an experiment needs after preprocessing."""
    df: pd.DataFrame
    scaled: dict
    x_scaler: StandardScaler
    y_scaler: StandardScaler
    feature_cols: list
    y_test: np.ndarray            # actual test prices
    y_test_ret: np.ndarray        # actual test log returns (None in level mode)
    test_dates: pd.DatetimeIndex
    base_test: np.ndarray         # previous-month price for each test target

    @property
    def input_size(self):
        return self.scaled["train"][0].shape[-1]

    def returns(self, split):
        """Unscaled target returns for a split ('train', 'val' or 'test')."""
        return self.y_scaler.inverse_transform(self.scaled[split][1]).reshape(-1)


def prepare(cfg: ExperimentConfig, only_target=False, df=None, save_scalers=True) -> Prepared:
    """Load, window, split and scale. `only_target=True` drops every column except the target."""
    if df is None:
        df = load_raw_data(cfg)
    feats = df[[cfg.target_col]].copy() if only_target else df
    if cfg.transform in (None, "none") and not cfg.publication_lags:
        df = feats      # v1 path: inputs are the raw levels
        X, y, dates, base, feature_cols, _ = make_supervised_sequences(df, cfg)
    else:
        feats = build_features(feats, cfg)
        X, y, dates, base, feature_cols, _ = make_supervised_sequences(feats, cfg, prices=df[cfg.target_col])
    split = chronological_split(X, y, dates, base, cfg)
    scaled, x_scaler, y_scaler = fit_scalers_and_transform(split, cfg, save=save_scalers)

    _, y_test_scaled, test_dates, base_test = scaled["test"]
    y_test_target = y_scaler.inverse_transform(y_test_scaled).reshape(-1)
    if cfg.predict_log_return:
        y_test_ret = y_test_target
        y_test = base_test * np.exp(y_test_ret)
    else:
        y_test_ret = None
        y_test = y_test_target

    return Prepared(df, scaled, x_scaler, y_scaler, feature_cols, y_test, y_test_ret, test_dates, base_test)


def to_price(pred_out, prep: Prepared, cfg: ExperimentConfig):
    """Model output (inverse-scaled) -> (price, return or None)."""
    if cfg.predict_log_return:
        return prep.base_test * np.exp(pred_out), pred_out
    return pred_out, None
