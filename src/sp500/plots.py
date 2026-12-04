"""Figures. Experiment-time plots plus the summary figures (horizon, lag, predictions)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def plot_learning_curve(hist_df, model_name, cfg):
    plt.figure(figsize=(8, 5))
    plt.plot(hist_df["epoch"], hist_df["train_loss"], label="train_loss")
    plt.plot(hist_df["epoch"], hist_df["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title(f"Learning Curve - {model_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.figure_dir, f"learning_curve_{model_name}.png"), dpi=200)
    plt.close()


def plot_raw_data(df, cfg):
    plt.figure(figsize=(10, 5))
    plt.plot(df.index, df[cfg.target_col], label=cfg.target_col)
    plt.xlabel("Date")
    plt.ylabel(cfg.target_col)
    plt.title(f"Raw Target Series - {cfg.target_col}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.figure_dir, "raw_target_series.png"), dpi=200)
    plt.close()

    # Standardised comparison of a few key variables
    cols = [c for c in ["FedRate", "CPI", "M2", "Gold", "WTI", "SP500", cfg.target_col] if c in df.columns]
    cols = list(dict.fromkeys(cols))[:6]
    norm = (df[cols] - df[cols].mean()) / df[cols].std()
    plt.figure(figsize=(11, 6))
    for c in cols:
        plt.plot(norm.index, norm[c], label=c)
    plt.xlabel("Date")
    plt.ylabel("Standardized value")
    plt.title("Raw Data Comparison - Standardized Major Variables")
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.figure_dir, "raw_data_standardized_comparison.png"), dpi=200)
    plt.close()


def plot_prediction_comparison(result_df, cfg):
    plt.figure(figsize=(12, 6))
    plt.plot(result_df["Date"], result_df["Actual"], label="Actual", linewidth=2)
    for col in result_df.columns:
        if col not in ["Date", "Actual"]:
            plt.plot(result_df["Date"], result_df[col], label=col, alpha=0.85)
    plt.xlabel("Date")
    plt.ylabel(cfg.target_col)
    plt.title(f"Prediction Comparison on Test Set - Target: {cfg.target_col}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.figure_dir, "prediction_comparison_all_models.png"), dpi=200)
    plt.close()


def plot_error_comparison(metrics_df, cfg):
    for metric in ["MAE", "RMSE", "MAPE(%)", "DirectionAcc(%)"]:
        plt.figure(figsize=(9, 5))
        plt.bar(metrics_df["Model"], metrics_df[metric])
        plt.xticks(rotation=25, ha="right")
        plt.ylabel(metric)
        plt.title(f"Model Comparison - {metric}")
        plt.tight_layout()
        safe_metric = metric.replace("%", "pct").replace("(", "").replace(")", "")
        plt.savefig(os.path.join(cfg.figure_dir, f"metric_comparison_{safe_metric}.png"), dpi=200)
        plt.close()


def plot_lag_attention(attn, cfg):
    mean_attn = attn.mean(axis=0)
    lags = np.arange(cfg.seq_len, 0, -1)  # oldest to most recent
    plt.figure(figsize=(9, 5))
    plt.bar([f"t-{l}" for l in lags], mean_attn)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Mean Attention Weight")
    plt.title("Lag Importance - Proposed Lag-Aware Attention LSTM")
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.figure_dir, "lag_attention_importance.png"), dpi=200)
    plt.close()

    pd.DataFrame({"Lag": [f"t-{l}" for l in lags], "MeanAttention": mean_attn}).to_csv(
        os.path.join(cfg.result_dir, "lag_attention_importance.csv"), index=False, encoding="utf-8-sig"
    )


# ---------------------------------------------------------------------------
# Summary figures (read the CSVs written by the experiment commands)
# ---------------------------------------------------------------------------
DISPLAY_NAME = {
    "LagAware_Attention_LSTM": "LagAware (proposed)",
    "Vanilla_LSTM": "Vanilla",
    "Attention_LSTM": "Attention",
    "TFT_Style_Transformer": "TFT-Style",
    "LagAware_Attention_LSTM_XGBoost": "LagAware+XGB",
}

HORIZON_STYLE = {
    "LagAware (proposed)": dict(color="#c0392b", lw=2.6, marker="o", ms=7, zorder=5),
    "Vanilla":             dict(color="#2980b9", lw=1.3, marker="s", ms=4, alpha=0.8),
    "Attention":           dict(color="#27ae60", lw=1.3, marker="^", ms=4, alpha=0.8),
    "TFT-Style":           dict(color="#8e44ad", lw=1.3, marker="D", ms=4, alpha=0.8),
    "LagAware+XGB":        dict(color="#e67e22", lw=1.3, marker="v", ms=4, alpha=0.8),
}

# Random-walk RMSE and majority-direction baselines per horizon (v1 console output).
V1_HORIZONS = [1, 3, 6, 12]
V1_RW_RMSE = [225.15, 348.69, 542.49, 887.18]
V1_MAJORITY = [63.93, 70.0, 76.67, 79.31]


def plot_horizon_summary(result_root):
    """RMSE, R² and direction accuracy by forecast horizon (fig4_horizon.png)."""
    df = pd.read_csv(os.path.join(result_root, "horizon_summary.csv"), encoding="utf-8-sig")
    out_dir = os.path.join(result_root, "figures")
    os.makedirs(out_dir, exist_ok=True)

    def series(model_key, col):
        sub = df[df["Model"] == model_key].sort_values("Horizon")
        return sub["Horizon"].tolist(), sub[col].tolist()

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    panels = [("RMSE_mean", "(a) RMSE", "RMSE"), ("R2_mean", "(b) R²", "R²"),
              ("DirectionAcc(%)_mean", "(c) Direction Accuracy", "Direction Acc (%)")]
    for i, (col, title, ylabel) in enumerate(panels):
        for key, disp in DISPLAY_NAME.items():
            h, y = series(key, col)
            if h:
                ax[i].plot(h, y, label=disp if i == 0 else None, **HORIZON_STYLE[disp])
        ax[i].set_title(title)
        ax[i].set_xlabel("Horizon (months)")
        ax[i].set_ylabel(ylabel)
    ax[0].plot(V1_HORIZONS, V1_RW_RMSE, color="gray", ls="--", lw=1.5, label="Random walk", zorder=1)
    ax[2].plot(V1_HORIZONS, V1_MAJORITY, color="gray", ls="--", lw=1.5, label="Majority baseline", zorder=1)
    for a in ax:
        a.set_xticks(V1_HORIZONS)
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8, loc="upper left")
    ax[2].legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    out = os.path.join(out_dir, "fig4_horizon.png")
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def plot_lag_multiseed(result_root):
    """Per-seed lag attention curves for both attention models (fig3_lag.png)."""
    df = pd.read_csv(os.path.join(result_root, "lag_weights_multiseed.csv"), encoding="utf-8-sig")
    out_dir = os.path.join(result_root, "figures")
    os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    models = ["Attention_LSTM", "LagAware_Attention_LSTM"]
    titles = ["Attention LSTM (general)", "LagAware (proposed)"]
    for ax, model, title in zip(axes, models, titles):
        sub = df[df["Model"] == model]
        for seed in sorted(sub["Seed"].unique()):
            s = sub[sub["Seed"] == seed].sort_values("LagIdx")
            ax.plot(s["LagIdx"], s["Weight"], marker="o", markersize=3, color="gray", alpha=0.6, linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("Lag (t-n)")
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Attention weight")
    plt.tight_layout()
    out = os.path.join(out_dir, "fig3_lag.png")
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def plot_pred_vs_actual(result_root, seed=42, pred_col="LagAware_Attention_LSTM"):
    """Actual vs predicted index for the 1- and 12-month horizons (fig5_pred_vs_actual.png)."""
    out_dir = os.path.join(result_root, "figures")
    os.makedirs(out_dir, exist_ok=True)

    def load(h):
        path = os.path.join(result_root, f"horizon_{h}", f"seed_{seed}", "test_predictions.csv")
        d = pd.read_csv(path, encoding="utf-8-sig")
        d["Date"] = pd.to_datetime(d["Date"])
        return d

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.3), sharey=True)
    for a, h, title in [(ax[0], 1, "(a) 1-month horizon"), (ax[1], 12, "(b) 12-month horizon")]:
        d = load(h)
        a.plot(d["Date"], d["Actual"], color="black", lw=2, label="Actual")
        a.plot(d["Date"], d[pred_col], color="#c0392b", lw=1.8, ls="--", label="LagAware prediction")
        a.set_title(title)
        a.set_xlabel("Date")
        a.legend()
        a.grid(alpha=0.3)
    ax[0].set_ylabel("S&P 500 Index")
    plt.tight_layout()
    out = os.path.join(out_dir, "fig5_pred_vs_actual.png")
    plt.savefig(out, dpi=150)
    plt.close()
    return out
