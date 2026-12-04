"""One full run: four neural models + LagAware/XGBoost hybrid + naive baselines."""
import json
import logging
import os
from dataclasses import asdict

import pandas as pd

from ..baselines import compute_baselines
from ..config import ExperimentConfig
from ..data import prepare, to_price
from ..metrics import calc_metrics
from ..models import MODEL_NAMES, model_category
from ..plots import (plot_error_comparison, plot_lag_attention, plot_prediction_comparison,
                     plot_raw_data)
from ..train import get_device, predict_lag_xgb, set_seed, train_xgboost_on_lag_features
from .common import predict, train_models

log = logging.getLogger(__name__)

HYBRID = "LagAware_Attention_LSTM_XGBoost"


def run_main(cfg: ExperimentConfig):
    """Returns (metrics_df, predictions_df) and writes them to cfg.result_dir."""
    set_seed(cfg.seed)
    for d in (cfg.model_dir, cfg.result_dir, cfg.figure_dir):
        os.makedirs(d, exist_ok=True)
    device = get_device()
    log.info("run: target=%s seed=%s horizon=%s device=%s", cfg.target_col, cfg.seed, cfg.horizon, device)

    prep = prepare(cfg)
    plot_raw_data(prep.df, cfg)

    all_preds = {"Date": prep.test_dates, "Actual": prep.y_test}
    metric_rows = []
    model_paths = {}

    trained = train_models(prep, cfg, MODEL_NAMES, device,
                           post=lambda name, model: (model, predict(model, prep, device)))
    for name in MODEL_NAMES:
        pred, pred_ret = to_price(trained[name][1], prep, cfg)
        metrics = calc_metrics(prep.y_test, pred, prep.y_test_ret, pred_ret)
        metrics.update({"Model": name, "Category": model_category(name)})
        metric_rows.append(metrics)
        all_preds[name] = pred
        model_paths[name] = os.path.join(cfg.model_dir, f"{name}.pt")

    # Hybrid: LagAware features -> XGBoost
    lag_model = trained["LagAware_Attention_LSTM"][0]
    xgb, xgb_path = train_xgboost_on_lag_features(lag_model, prep.scaled, cfg, device)
    pred_out, test_attn = predict_lag_xgb(lag_model, xgb, prep.scaled["test"][0], prep.y_scaler, device)
    pred, pred_ret = to_price(pred_out, prep, cfg)
    metrics = calc_metrics(prep.y_test, pred, prep.y_test_ret, pred_ret)
    metrics.update({"Model": HYBRID, "Category": model_category(HYBRID)})
    metric_rows.append(metrics)
    all_preds[HYBRID] = pred
    model_paths[HYBRID] = xgb_path
    plot_lag_attention(test_attn, cfg)

    result_df = pd.DataFrame(all_preds)
    result_df.to_csv(os.path.join(cfg.result_dir, "test_predictions.csv"), index=False, encoding="utf-8-sig")

    cols = ["Category", "Model", "MAE", "RMSE", "MAPE(%)", "R2", "DirectionAcc(%)"]
    metrics_df = pd.DataFrame(metric_rows)[cols].sort_values("RMSE")
    metrics_df.to_csv(os.path.join(cfg.result_dir, "model_comparison_metrics.csv"), index=False, encoding="utf-8-sig")

    baseline_df = compute_baselines(prep.y_test, prep.y_test_ret, prep.base_test)
    baseline_df.to_csv(os.path.join(cfg.result_dir, "baseline_comparison.csv"), index=False, encoding="utf-8-sig")

    plot_prediction_comparison(result_df, cfg)
    plot_error_comparison(metrics_df, cfg)

    with open(os.path.join(cfg.result_dir, "experiment_config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2, ensure_ascii=False)
    with open(os.path.join(cfg.result_dir, "saved_model_paths.json"), "w", encoding="utf-8") as f:
        json.dump(model_paths, f, indent=2, ensure_ascii=False)

    log.info("results (lowest RMSE first):\n%s", metrics_df.to_string(index=False))
    log.info("baselines:\n%s", baseline_df.to_string(index=False))
    return metrics_df, result_df
