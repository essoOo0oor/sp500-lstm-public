"""Ablations: all 20 variables vs S&P 500 only, and hidden size 64 vs 32."""
import logging
import os
from dataclasses import replace

import pandas as pd

from ..config import ExperimentConfig
from ..data import prepare, to_price
from ..metrics import calc_metrics
from ..train import get_device, set_seed
from .common import predict, save_csv, summarize, train_models

log = logging.getLogger(__name__)

ABLATION_MODELS = ["Vanilla_LSTM", "Attention_LSTM", "LagAware_Attention_LSTM"]
METRICS = ["MAE", "RMSE", "R2", "DirectionAcc(%)"]

# (setting tag, only S&P 500?, hidden size, group)
SETTINGS = [
    ("features_all20", False, 64, "feature"),
    ("sp500_only", True, 64, "feature"),
    ("hidden64", False, 64, "size"),
    ("hidden32", False, 32, "size"),
]


def run_setting(cfg: ExperimentConfig, tag, only_target, device):
    """One ablation setting with the three LSTM models. Returns metric rows."""
    set_seed(cfg.seed)
    prep = prepare(cfg, only_target=only_target)
    preds = train_models(prep, cfg, ABLATION_MODELS, device, tag=tag,
                         post=lambda name, model: predict(model, prep, device))
    rows = []
    for name in ABLATION_MODELS:
        pred, pred_ret = to_price(preds[name], prep, cfg)
        m = calc_metrics(prep.y_test, pred, prep.y_test_ret, pred_ret)
        m.update({"Setting": tag, "Model": name})
        rows.append(m)
    return rows


def run_ablation(cfg: ExperimentConfig, seeds, result_root, model_root):
    """Writes ablation_{feature,size}_{multiseed,summary}.csv to result_root."""
    device = get_device()
    rows = {"feature": [], "size": []}
    for seed in seeds:
        log.info("=== ablation seed %s ===", seed)
        for tag, only_target, hidden, group in SETTINGS:
            c = replace(cfg, seed=seed, hidden_size=hidden).with_dirs(
                os.path.join(result_root, "ablation", f"seed_{seed}"),
                os.path.join(model_root, "ablation", f"seed_{seed}"))
            for r in run_setting(c, tag, only_target, device):
                r["Seed"] = seed
                rows[group].append(r)

    summaries = {}
    for group in ("feature", "size"):
        raw = pd.DataFrame(rows[group])
        save_csv(raw, os.path.join(result_root, f"ablation_{group}_multiseed.csv"))
        sm = summarize(raw, ["Setting", "Model"], METRICS)
        save_csv(sm, os.path.join(result_root, f"ablation_{group}_summary.csv"))
        log.info("%s ablation:\n%s", group, sm.to_string(index=False))
        summaries[group] = sm
    return summaries
