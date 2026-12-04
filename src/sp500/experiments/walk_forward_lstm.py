"""Attention LSTM in the same 1-month walk-forward as the simple baselines.

Shared with `walk_forward`: the forecast months, the target, the yearly refit dates and
the seven input variables, including the extra month of delay on the two yield inputs.
The baseline forecasts come from `run_walk_forward` itself.

History seen. Ridge reads one feature row, the one known at the origin t-1. The LSTM
reads 12 rows (those used by Ridge for months t-11 .. t), so it sees returns of months
t-12 .. t-1, yields up to t-2 and back to t-14, and 12-month momentum values that reach
back to the month-end price of t-24.

Settings were fixed before the first run on real data and are not tuned: they are the
repository's existing v1.1 values (window 12, hidden 64, 2 layers, dropout 0.2, AdamW
lr 1e-3, batch 16, at most 300 epochs, patience 20, seeds 42 1 2 3 4).

At each refit only months before the block's first forecast are used. The last 15% of
those sequences (the existing `val_ratio`) drive early stopping and the learning-rate
schedule; the scalers are fitted on the remaining 85%, and the model is not refitted on
the validation months afterwards. The weights then stay fixed for the whole block while
the input window moves forward each month.
"""
import json
import logging
import os
import platform
import tempfile
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import sklearn
import torch

from ..config import DEFAULT_SEEDS, V1_1
from ..data import fit_scalers_and_transform
from ..metrics import return_metrics
from ..train import get_device, predict_torch_model
from .common import save_csv, train_models
from .walk_forward import (DEFAULT_END, DEFAULT_START, INPUT_COLUMNS, MIN_TRAIN,
                           RATE_DELAY, _check_inputs, _describe_raw, _month_strings,
                           load_monthly, make_features, run_walk_forward, summarize, warn_seen_months)

log = logging.getLogger(__name__)

MODEL = "Attention_LSTM"
LSTM_CFG = V1_1


def seed_column(seed):
    return f"AttentionLSTM_seed{seed}"


def make_windows(X: pd.DataFrame, y: pd.Series, seq_len: int):
    """Sequence for target month t = feature rows t-seq_len+1 .. t (row t is known at t-1).
    Returns (windows, targets, target months) for every month with a complete window."""
    complete = X.notna().all(axis=1) & y.notna()
    start = complete.idxmax()
    X, y = X.loc[start:], y.loc[start:]
    values = X.to_numpy(dtype=np.float32)
    windows = np.stack([values[i - seq_len + 1:i + 1] for i in range(seq_len - 1, len(values))])
    targets = y.iloc[seq_len - 1:].to_numpy(dtype=np.float32).reshape(-1, 1)
    return windows, targets, X.index[seq_len - 1:]


def _fit_and_forecast(scaled, y_scaler, seed, cfg, work_dir, device):
    """Train one seed with the existing training loop; return (block forecasts, history)."""
    cfg = replace(cfg, seed=seed).with_dirs(work_dir, os.path.join(work_dir, "models"))
    prep = SimpleNamespace(scaled=scaled, input_size=scaled["train"][0].shape[-1])
    forecasts = train_models(
        prep, cfg, [MODEL], device,
        post=lambda name, model: predict_torch_model(model, scaled["test"][0], y_scaler, device))[MODEL]
    history = pd.read_csv(os.path.join(cfg.result_dir, f"history_{MODEL}.csv"), encoding="utf-8-sig")
    return forecasts, history


def run_lstm_walk_forward(df, seeds=DEFAULT_SEEDS, start=DEFAULT_START, end=DEFAULT_END,
                          refit_every=12, cfg=None):
    """Returns (predictions: the baseline columns plus one column per seed, training log)."""
    cfg = LSTM_CFG if cfg is None else cfg
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be a non-empty list without repeats")
    predictions, refits = run_walk_forward(df, start, end, refit_every)

    X, y = make_features(_check_inputs(df, pd.Timestamp(end)))
    windows, targets, months = make_windows(X, y, cfg.seq_len)
    n_first = int((months < predictions.index[0]).sum())
    if n_first < MIN_TRAIN:
        raise ValueError(f"only {n_first} training sequences before {predictions.index[0]:%Y-%m}; "
                         f"need at least {MIN_TRAIN}")

    device = get_device()
    forecasts = {seed: pd.Series(np.nan, index=predictions.index) for seed in seeds}
    training = []
    threads = torch.get_num_threads()
    torch.set_num_threads(1)           # same numbers whatever the machine's core count
    try:
        for first in refits.index:
            block = predictions.index[predictions.index >= first][:refit_every]
            past = np.flatnonzero(months < first)
            n_val = int(len(past) * cfg.val_ratio)
            rows = {"train": past[:-n_val], "val": past[-n_val:], "test": months.get_indexer(block)}
            split = {k: (windows[i], targets[i], months[i], None) for k, i in rows.items()}
            scaled, _, y_scaler = fit_scalers_and_transform(split, cfg, save=False)

            for seed in seeds:
                with tempfile.TemporaryDirectory() as work_dir:
                    forecasts[seed].loc[block], history = _fit_and_forecast(
                        scaled, y_scaler, seed, cfg, work_dir, device)
                best = int(history["val_loss"].idxmin())
                train_months, val_months = months[rows["train"]], months[rows["val"]]
                training.append({
                    "Seed": seed, "FirstTarget": first, "TrainEnd": val_months[-1],
                    "n_train": len(train_months), "n_val": len(val_months),
                    "TrainFirst": train_months[0], "TrainLast": train_months[-1],
                    "ValFirst": val_months[0], "ValLast": val_months[-1],
                    "EpochsRun": len(history), "BestEpoch": int(history["epoch"].iloc[best]),
                    "BestValLoss": float(history["val_loss"].iloc[best]),
                })
                log.info("refit %s seed %s: %d epochs", f"{first:%Y-%m}", seed, len(history))
    finally:
        torch.set_num_threads(threads)

    for seed in seeds:
        predictions[seed_column(seed)] = forecasts[seed]
    return predictions, pd.DataFrame(training)


def summarize_lstm(predictions: pd.DataFrame, seeds):
    """(summary, per-seed scores). The Attention_LSTM row is the mean and sample std of the
    per-seed scores, not the score of an averaged (ensemble) forecast."""
    benchmark = predictions["HistMean"].to_numpy()
    seed_metrics = pd.DataFrame([
        {"Seed": s, **return_metrics(predictions["Actual"], predictions[seed_column(s)], benchmark)}
        for s in seeds])

    summary = summarize(predictions)
    row = {**summary.iloc[0].to_dict(), "Model": MODEL, "n_seeds": len(seeds)}
    for metric in seed_metrics.columns.drop("Seed"):
        row[metric] = float(seed_metrics[metric].mean())
        row[f"{metric}_std"] = float(seed_metrics[metric].std(ddof=1))
    return pd.concat([summary, pd.DataFrame([row])], ignore_index=True), seed_metrics


def run_experiment(raw_path, out_dir, seeds=DEFAULT_SEEDS, start=DEFAULT_START, end=DEFAULT_END,
                   refit_every=12):
    """Run the comparison on a raw snapshot and write forecasts, scores and settings."""
    seeds = list(seeds)
    includes_seen = warn_seen_months(end)
    predictions, training = run_lstm_walk_forward(load_monthly(raw_path), seeds, start, end, refit_every)
    summary, seed_metrics = summarize_lstm(predictions, seeds)

    out_dir = Path(out_dir)
    save_csv(_month_strings(predictions), str(out_dir / "predictions.csv"))
    save_csv(_month_strings(training.set_index("Seed")), str(out_dir / "training.csv"))
    save_csv(seed_metrics, str(out_dir / "seed_metrics.csv"))
    save_csv(summary, str(out_dir / "summary.csv"))

    raw_name, raw_sha = _describe_raw(raw_path)
    settings = {k: asdict(LSTM_CFG)[k] for k in
                ("seq_len", "hidden_size", "num_layers", "dropout", "lr", "batch_size",
                 "epochs", "patience", "val_ratio")}
    features = make_features(load_monthly(raw_path))[0].columns
    info = {
        "raw": raw_name, "raw_sha256_lf": raw_sha, "model": MODEL, "seeds": seeds,
        "start": f"{predictions.index[0]:%Y-%m}", "end": f"{predictions.index[-1]:%Y-%m}",
        "refit_every": refit_every, "includes_seen_months": includes_seen,
        "input_columns": INPUT_COLUMNS, "features": list(features),
        "rate_delay_months": RATE_DELAY, "settings": settings,
        "first_refit_samples": {"train": int(training["n_train"].iloc[0]),
                                "val": int(training["n_val"].iloc[0])},
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "device": get_device().type, "torch_threads": 1,
        "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
    }
    (out_dir / "run.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    log.info("walk-forward summary\n%s", summary.round(4).to_string(index=False))
    return predictions, summary
