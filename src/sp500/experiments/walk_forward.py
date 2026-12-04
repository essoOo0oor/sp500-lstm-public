"""Expanding-window, 1-month-ahead walk-forward for the simple baselines.

Timing. The forecast for target month t is made at the origin, the end of month t-1.
The target is the log return log(P_t / P_{t-1}) of month-end S&P 500 closes.

- Updated every month: the inputs and the expanding HistMean. Price-based inputs are dated
  t-1 or earlier; the two Treasury-yield inputs are delayed one more month (t-2 or earlier).
- Updated only at a refit (every `refit_every` months from the first target; January
  with the default start): AR(1) coefficients, the Ridge scaler, coefficients and
  regularisation strength. A refit uses target months strictly before its first forecast.
  Choosing the strength is a separate inner loop at each refit: over the last 36 training
  months the scaler and Ridge are refit every month to score one-step forecasts.

Inputs are limited to market series. Macro series are left out because their real-time
availability has not been verified (the snapshot holds latest revised values), and the
Gold/WTI/Silver futures because the snapshot has empty months. The snapshot records no
publication timestamps for the yields, so they get a fixed one-month delay. That is a
conservative rule, not a vintage reconstruction.
"""
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

from ..config import PROJECT_ROOT
from ..metrics import return_metrics

log = logging.getLogger(__name__)

TARGET = "SP500"
INPUT_COLUMNS = ["SP500", "NASDAQ", "VIX", "DXY", "T10Y", "T2Y"]
LOG_COLUMNS = ["SP500", "NASDAQ", "VIX", "DXY"]
MODELS = ("HistMean", "ZeroReturn", "AR1", "Ridge")

DEFAULT_START = "2012-01"      # 131 Ridge / 142 AR(1) training months at the first forecast
DEFAULT_END = "2021-04"        # last month usable for model selection
SEEN_FROM = "2021-05"          # 2021-05 to 2026-05 was already looked at during exploration
RATE_DELAY = 1                 # extra months before a yield observation is used
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
VALIDATION_MONTHS = 36         # inner one-step validation used to pick the Ridge alpha
MIN_TRAIN = 120


def load_monthly(raw_path) -> pd.DataFrame:
    """Raw snapshot indexed by month, with no filling of any kind."""
    df = pd.read_csv(raw_path, encoding="utf-8-sig", index_col=0, parse_dates=True)
    return df.sort_index().apply(pd.to_numeric, errors="coerce")


def _check_inputs(df, end):
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"input columns missing from the data: {missing}")
    if end not in df.index:
        raise ValueError(f"end month {end:%Y-%m} is not in the data (last: {df.index.max():%Y-%m})")
    # Cut first: nothing after the end month can reach any computation below.
    df = df.loc[:end, INPUT_COLUMNS].replace([np.inf, -np.inf], np.nan)
    df = df.loc[df.dropna(how="any").index.min():]
    full = pd.date_range(df.index[0], end, freq="MS")
    if not df.index.equals(full):
        raise ValueError("the data must have exactly one row per month, dated the first of the month")
    gaps = df.columns[df.isna().any()]
    if len(gaps):
        raise ValueError(f"missing values in {list(gaps)}; refusing to fill them")
    if (df[LOG_COLUMNS] <= 0).any().any():
        raise ValueError(f"non-positive values in {LOG_COLUMNS}; cannot take logs")
    return df


def make_features(df: pd.DataFrame):
    """Return (X, y); y[t] is the return of month t. Row t of X uses months t-1 and earlier,
    and for the yield inputs (term_spread, t10y_diff_1) months t-1-RATE_DELAY and earlier."""
    price = np.log(df[TARGET])
    y = price.diff().rename("return")
    market = pd.DataFrame({
        "sp500_ret_1": y,
        "sp500_mom_12": price.diff(12),
        "nasdaq_ret_1": np.log(df["NASDAQ"]).diff(),
        "vix_log": np.log(df["VIX"]),
        "dxy_ret_1": np.log(df["DXY"]).diff(),
    })
    rates = pd.DataFrame({
        "term_spread": df["T10Y"] - df["T2Y"],
        "t10y_diff_1": df["T10Y"].diff(),
    })
    return pd.concat([market.shift(1), rates.shift(1 + RATE_DELAY)], axis=1), y


def _fit_ridge(X, y, alpha):
    scaler = StandardScaler().fit(X)
    return scaler, Ridge(alpha=alpha).fit(scaler.transform(X), y)


def _select_alpha(X, y, alphas, validation_months):
    """Smallest one-step squared error over the last `validation_months` training months,
    each predicted from the months before it. Ties go to the stronger penalty."""
    if len(alphas) == 1:
        return float(alphas[0])
    errors = {}
    for alpha in sorted(alphas, reverse=True):
        sse = 0.0
        for j in range(len(X) - validation_months, len(X)):
            scaler, model = _fit_ridge(X[:j], y[:j], alpha)
            sse += float((y[j] - model.predict(scaler.transform(X[j:j + 1]))[0]) ** 2)
        errors[alpha] = sse
    return float(min(errors, key=errors.get))


def run_walk_forward(df, start=DEFAULT_START, end=DEFAULT_END, refit_every=12,
                     alphas=RIDGE_ALPHAS, validation_months=VALIDATION_MONTHS, min_train=MIN_TRAIN):
    """Forecast every month from `start` to `end` (both inclusive).

    Returns (predictions indexed by target month, refit table indexed by the first
    target month of each refit block). All values are monthly log returns.
    """
    if refit_every < 1:
        raise ValueError("refit_every must be at least 1")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start > end:
        raise ValueError("start is after end")
    df = _check_inputs(df, end)
    X, y = make_features(df)
    features = list(X.columns)
    lag = y.shift(1)
    ar_ok = y.notna() & lag.notna()
    ridge_ok = y.notna() & X.notna().all(axis=1)
    targets = df.index[df.index >= start]

    n_first = int(ridge_ok[ridge_ok.index < start].sum())
    if n_first < max(min_train, validation_months + 2):
        raise ValueError(f"only {n_first} training observations before {start:%Y-%m}; "
                         f"need at least {max(min_train, validation_months + 2)}")

    predictions, refits = [], []
    for i in range(0, len(targets), refit_every):
        block = targets[i:i + refit_every]
        past = df.index < block[0]
        train_end = df.index[past][-1]

        ar_rows = past & ar_ok
        ar = LinearRegression().fit(lag[ar_rows].to_numpy().reshape(-1, 1), y[ar_rows].to_numpy())

        ridge_rows = past & ridge_ok
        X_train, y_train = X[ridge_rows].to_numpy(), y[ridge_rows].to_numpy()
        alpha = _select_alpha(X_train, y_train, alphas, validation_months)
        scaler, ridge = _fit_ridge(X_train, y_train, alpha)

        refits.append({
            "FirstTarget": block[0], "TrainEnd": train_end,
            "n_AR1": int(ar_rows.sum()), "n_Ridge": int(ridge_rows.sum()),
            "AR1_const": float(ar.intercept_), "AR1_slope": float(ar.coef_[0]),
            "RidgeAlpha": alpha, "Ridge_const": float(ridge.intercept_),
            **{f"coef_{name}": float(c) for name, c in zip(features, ridge.coef_)},
        })

        ar_pred = ar.predict(lag[block].to_numpy().reshape(-1, 1))
        ridge_pred = ridge.predict(scaler.transform(X.loc[block].to_numpy()))
        for k, month in enumerate(block):
            predictions.append({
                "Target": month, "Origin": month - pd.DateOffset(months=1), "TrainEnd": train_end,
                "Actual": float(y[month]),
                "HistMean": float(y[y.index < month].mean()),
                "ZeroReturn": 0.0,
                "AR1": float(ar_pred[k]),
                "Ridge": float(ridge_pred[k]),
                "RidgeAlpha": alpha,
            })

    return (pd.DataFrame(predictions).set_index("Target"),
            pd.DataFrame(refits).set_index("FirstTarget"))


def summarize(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return RMSE and R2_OS against the expanding HistMean forecast of the same months."""
    rows = []
    for name in MODELS:
        m = return_metrics(predictions["Actual"], predictions[name], predictions["HistMean"].to_numpy())
        if name == "ZeroReturn":        # a zero forecast has no direction
            m["UpRatio(%)"] = m["DirectionAcc(%)"] = np.nan
        rows.append({"Model": name, "N": len(predictions),
                     "Start": f"{predictions.index[0]:%Y-%m}", "End": f"{predictions.index[-1]:%Y-%m}", **m})
    return pd.DataFrame(rows)


def _month_strings(table):
    out = table.reset_index()
    for col in out.select_dtypes(include="datetime").columns:
        out[col] = out[col].dt.strftime("%Y-%m")
    return out


def _describe_raw(raw_path):
    """Path (relative to the project when possible, never a personal folder) and content hash."""
    path = Path(raw_path).resolve()
    name = path.relative_to(PROJECT_ROOT).as_posix() if path.is_relative_to(PROJECT_ROOT) else path.name
    digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return name, digest


def warn_seen_months(end):
    """Flag runs whose end reaches or passes the start of the exploratory period."""
    includes_seen = pd.Timestamp(end) >= pd.Timestamp(SEEN_FROM)
    if includes_seen:
        log.warning("the window reaches %s or later and passes the comparison cutoff (2021-04). "
                    "May 2021 through May 2026 was used for exploration; "
                    "keep these scores out of model selection", SEEN_FROM)
    return bool(includes_seen)


def run_experiment(raw_path, out_dir, start=DEFAULT_START, end=DEFAULT_END, refit_every=12,
                   alphas=RIDGE_ALPHAS):
    """Run the walk-forward on a raw snapshot and write predictions, summary and settings."""
    from .common import save_csv

    includes_seen = warn_seen_months(end)

    predictions, refits = run_walk_forward(load_monthly(raw_path), start, end, refit_every, alphas)
    summary = summarize(predictions)

    out_dir = Path(out_dir)
    save_csv(_month_strings(predictions), str(out_dir / "predictions.csv"))
    save_csv(_month_strings(refits), str(out_dir / "refits.csv"))
    save_csv(summary, str(out_dir / "summary.csv"))

    raw_name, raw_sha = _describe_raw(raw_path)
    settings = {
        "raw": raw_name, "raw_sha256_lf": raw_sha,
        "start": f"{predictions.index[0]:%Y-%m}", "end": f"{predictions.index[-1]:%Y-%m}",
        "refit_every": refit_every, "includes_seen_months": includes_seen,
        "input_columns": INPUT_COLUMNS, "rate_delay_months": RATE_DELAY, "ridge_alphas": list(alphas),
        "validation_months": VALIDATION_MONTHS, "min_train": MIN_TRAIN,
        "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
    }
    (out_dir / "run.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    log.info("walk-forward summary\n%s", summary.round(4).to_string(index=False))
    return predictions, summary
