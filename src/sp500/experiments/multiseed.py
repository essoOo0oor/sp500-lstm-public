"""Repeat the main run over seeds, optionally over forecast horizons."""
import logging
import os
from dataclasses import replace

import pandas as pd

from ..config import ExperimentConfig
from .common import save_csv, summarize
from .main_run import run_main

log = logging.getLogger(__name__)

METRICS = ["MAE", "RMSE", "R2", "DirectionAcc(%)"]


def run_multiseed(cfg: ExperimentConfig, seeds, result_root, model_root):
    """Writes <root>/seed_<s>/, multiseed_raw.csv and multiseed_summary.csv."""
    rows = []
    for seed in seeds:
        log.info("=== seed %s ===", seed)
        c = replace(cfg, seed=seed).with_dirs(os.path.join(result_root, f"seed_{seed}"),
                                              os.path.join(model_root, f"seed_{seed}"))
        metrics_df, _ = run_main(c)
        for _, r in metrics_df.iterrows():
            rows.append({"Seed": seed, "Model": r["Model"], **{m: float(r[m]) for m in METRICS}})

    raw = pd.DataFrame(rows)
    save_csv(raw, os.path.join(result_root, "multiseed_raw.csv"))
    summary = summarize(raw, ["Model"], METRICS, sort_by="RMSE_mean")
    save_csv(summary, os.path.join(result_root, "multiseed_summary.csv"))
    log.info("summary:\n%s", summary.to_string(index=False))
    return summary


def run_horizons(cfg: ExperimentConfig, horizons, seeds, result_root, model_root):
    """Writes <root>/horizon_<h>/seed_<s>/, horizon_raw.csv and horizon_summary.csv."""
    rows = []
    for h in horizons:
        for seed in seeds:
            log.info("=== horizon %s | seed %s ===", h, seed)
            c = replace(cfg, horizon=h, seed=seed).with_dirs(
                os.path.join(result_root, f"horizon_{h}", f"seed_{seed}"),
                os.path.join(model_root, f"horizon_{h}", f"seed_{seed}"))
            metrics_df, _ = run_main(c)
            for _, r in metrics_df.iterrows():
                rows.append({"Horizon": h, "Seed": seed, "Model": r["Model"],
                             **{m: float(r[m]) for m in METRICS}})

    raw = pd.DataFrame(rows)
    save_csv(raw, os.path.join(result_root, "horizon_raw.csv"))
    summary = summarize(raw, ["Horizon", "Model"], METRICS, sort_by=["Horizon", "RMSE_mean"])
    save_csv(summary, os.path.join(result_root, "horizon_summary.csv"))
    log.info("summary:\n%s", summary.to_string(index=False))
    return summary
