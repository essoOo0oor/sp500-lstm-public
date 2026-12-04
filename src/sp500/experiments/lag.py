"""Where do the attention models put their weight across lags?"""
import logging
import os
from dataclasses import replace

import numpy as np
import pandas as pd

from ..config import ExperimentConfig
from ..data import prepare
from ..train import get_attention_weights, get_device, set_seed
from .common import save_csv, train_models

log = logging.getLogger(__name__)

ATTN_MODELS = ["Attention_LSTM", "LagAware_Attention_LSTM"]

# (case, hidden size, layers, only S&P 500?)
COMPARE_CASES = [
    ("base", 64, 2, False),
    ("sp500_only", 64, 2, True),
    ("hidden32", 32, 2, False),
    ("layer1", 32, 1, False),
]


def _mean_weights(cfg, only_target, device, tag):
    set_seed(cfg.seed)
    prep = prepare(cfg, only_target=only_target)
    X_te = prep.scaled["test"][0]
    return train_models(prep, cfg, ATTN_MODELS, device, tag=tag,
                        post=lambda name, model: get_attention_weights(model, X_te, device).mean(axis=0))


def run_lag_multiseed(cfg: ExperimentConfig, seeds, result_root, model_root):
    """Writes lag_weights_multiseed.csv and lag_weights_summary.csv."""
    device = get_device()
    rows = []
    for seed in seeds:
        log.info("=== lag attention seed %s ===", seed)
        c = replace(cfg, seed=seed).with_dirs(os.path.join(result_root, "lag", f"seed_{seed}"),
                                              os.path.join(model_root, "lag", f"seed_{seed}"))
        weights = _mean_weights(c, False, device, tag=f"lagms_{seed}")
        for name, w in weights.items():
            for i, wi in enumerate(w):
                lag = c.seq_len - i      # position i in the window is t-(seq_len - i)
                rows.append({"Seed": seed, "Model": name, "Lag": f"t-{lag}", "LagIdx": lag, "Weight": float(wi)})
            log.info("[%s] top lag t-%d (%.3f)", name, c.seq_len - int(np.argmax(w)), w.max())

    raw = pd.DataFrame(rows)
    save_csv(raw, os.path.join(result_root, "lag_weights_multiseed.csv"))
    summary = (raw.groupby(["Model", "Lag", "LagIdx"])["Weight"]
               .agg(Weight_mean="mean", Weight_std=lambda s: s.std(ddof=1))
               .round(4).reset_index().sort_values(["Model", "LagIdx"]))
    save_csv(summary, os.path.join(result_root, "lag_weights_summary.csv"))
    return summary


def run_lag_compare(cfg: ExperimentConfig, result_root, model_root):
    """Single seed, four settings. Writes lag_attention_compare.csv.
    (v1 ran this without fixing a seed; it is seeded now.)"""
    device = get_device()
    rows = []
    for case, hidden, layers, only_target in COMPARE_CASES:
        c = replace(cfg, hidden_size=hidden, num_layers=layers).with_dirs(
            os.path.join(result_root, "lag_compare"), os.path.join(model_root, "lag_compare"))
        labels = [f"t-{c.seq_len - i}" for i in range(c.seq_len)]
        for name, w in _mean_weights(c, only_target, device, tag=f"cmp_{case}").items():
            row = {"Case": case, "Model": name, "TopLag": labels[int(np.argmax(w))],
                   "TopWeight": round(float(w.max()), 4)}
            row.update({lab: round(float(v), 4) for lab, v in zip(labels, w)})
            rows.append(row)
    df = pd.DataFrame(rows)
    save_csv(df, os.path.join(result_root, "lag_attention_compare.csv"))
    return df
