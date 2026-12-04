"""Stage 2 diagnostics, computed from saved predictions (no retraining).

For every seed folder under a result root:
- return-based metrics per model: ReturnRMSE, R2_OS, PredStd, UpRatio, DirectionAcc
- return-space baselines fixed before the test period: HistMean, RandomWalk, TrainMajority
- attention diagnostics (roadmap 2-4) when the trained checkpoints are available:
  how much the attention weights vary across test samples, and how close the LagAware
  attention is to what the lag embedding alone produces (softmax(attn(E))).
"""
import glob
import json
import logging
import os
from dataclasses import fields

import numpy as np
import pandas as pd
import torch

from ..baselines import return_baselines
from ..config import ExperimentConfig
from ..data import prepare
from ..metrics import return_metrics
from ..models import build_model
from ..train import get_attention_weights
from .common import save_csv

log = logging.getLogger(__name__)

ATTN_MODELS = ["Attention_LSTM", "LagAware_Attention_LSTM"]
SUMMARY_METRICS = ["RMSE", "ReturnRMSE", "R2_OS(%)", "PredStd", "UpRatio(%)", "DirectionAcc(%)"]


def _load_cfg(seed_dir, raw_path=None, model_dir=None):
    with open(os.path.join(seed_dir, "experiment_config.json"), encoding="utf-8") as f:
        saved = json.load(f)
    known = {f.name for f in fields(ExperimentConfig)}
    cfg = ExperimentConfig(**{k: v for k, v in saved.items() if k in known})
    if raw_path:
        cfg.raw_path = raw_path
    if model_dir:
        cfg.model_dir = model_dir
    return cfg


def embedding_only_attention(model):
    """Attention the LagAware model would give if the LSTM output were zero: softmax(attn(E))."""
    with torch.no_grad():
        emb = model.lag_embedding.weight            # (seq_len, hidden)
        return torch.softmax(model.attn(emb).squeeze(-1), dim=0).cpu().numpy()


def attention_diagnostics(cfg, prep, seed):
    """Rows per attention model, or [] when checkpoints are missing."""
    rows, curves = [], {}
    X_te = prep.scaled["test"][0]
    labels = [f"t-{cfg.seq_len - i}" for i in range(cfg.seq_len)]
    for name in ATTN_MODELS:
        path = os.path.join(cfg.model_dir, f"{name}.pt")
        if not os.path.exists(path):
            return [], {}
        model = build_model(name, prep.input_size, cfg)
        model.load_state_dict(torch.load(path, map_location="cpu")["model_state_dict"])
        model.eval()
        w = get_attention_weights(model, X_te, torch.device("cpu"))     # (n_test, seq_len)
        mean_w, std_w = w.mean(axis=0), w.std(axis=0)
        row = {
            "Seed": seed, "Model": name,
            "TopLag": labels[int(np.argmax(mean_w))],
            "TopWeight": float(mean_w.max()),
            # average over lags of the std across test samples: 0 = same weights for every month
            "SampleStd": float(std_w.mean()),
            "SampleStdRel": float((std_w / np.maximum(mean_w, 1e-12)).mean()),
        }
        curves[name] = (mean_w, std_w)
        if name == "LagAware_Attention_LSTM":
            e = embedding_only_attention(model)
            row["EmbOnlyTopLag"] = labels[int(np.argmax(e))]
            row["EmbOnlyL1"] = float(np.abs(mean_w - e).sum())   # 0 = identical, 2 = disjoint
            row["EmbOnlyCorr"] = float(np.corrcoef(mean_w, e)[0, 1])
            curves["LagAware embedding only"] = (e, None)
        rows.append(row)
    return rows, curves


def plot_attention_diagnostics(curves, seq_len, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lags = np.arange(seq_len, 0, -1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, name, title in [(axes[0], "Attention_LSTM", "Attention LSTM"),
                            (axes[1], "LagAware_Attention_LSTM", "LagAware LSTM")]:
        m, s = curves[name]
        ax.plot(lags, m, marker="o", color="#c0392b", label="mean over test months")
        ax.fill_between(lags, m - s, m + s, color="#c0392b", alpha=0.2, label="± 1 std across months")
        if name == "LagAware_Attention_LSTM":
            e, _ = curves["LagAware embedding only"]
            ax.plot(lags, e, ls="--", color="black", label="softmax(attn(E)), embedding only")
        ax.set_title(title)
        ax.set_xlabel("Lag (months)")
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Attention weight")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def run_diagnostics(result_root, raw_path=None, model_root=None, figure_seed=42):
    """Writes diagnostics.csv, diagnostics_summary.csv, diagnostics_baselines.csv and
    attention_diagnostics.csv (if checkpoints exist) to result_root."""
    seed_dirs = sorted(glob.glob(os.path.join(result_root, "seed_*")))
    if not seed_dirs:
        raise FileNotFoundError(f"No seed_* folders in {result_root}. Run `python -m sp500 train` first.")

    rows, attn_rows, baselines = [], [], None
    for d in seed_dirs:
        seed = int(d.rsplit("_", 1)[1])
        model_dir = os.path.join(model_root, f"seed_{seed}") if model_root else None
        cfg = _load_cfg(d, raw_path, model_dir)
        prep = prepare(cfg, save_scalers=False)
        r_test, r_train = prep.returns("test"), prep.returns("train")
        train_mean = float(np.mean(r_train))

        preds = pd.read_csv(os.path.join(d, "test_predictions.csv"), encoding="utf-8-sig")
        if not np.allclose(preds["Actual"].to_numpy(), prep.y_test, rtol=1e-4):
            raise ValueError(f"{d}: saved predictions do not match the raw data / settings")
        price_metrics = pd.read_csv(os.path.join(d, "model_comparison_metrics.csv"),
                                    encoding="utf-8-sig").set_index("Model")

        for model in [c for c in preds.columns if c not in ("Date", "Actual")]:
            r_pred = np.log(preds[model].to_numpy() / prep.base_test)
            rows.append({"Seed": seed, "Model": model, "RMSE": float(price_metrics.loc[model, "RMSE"]),
                         **return_metrics(r_test, r_pred, train_mean)})

        if baselines is None:
            baselines = return_baselines(r_test, r_train)
            baselines.insert(1, "RMSE", [float(np.sqrt(np.mean((prep.y_test - prep.base_test * np.exp(train_mean)) ** 2))),
                                         float(np.sqrt(np.mean((prep.y_test - prep.base_test) ** 2))), np.nan])

        a_rows, curves = attention_diagnostics(cfg, prep, seed)
        attn_rows += a_rows
        if curves and seed == figure_seed:
            plot_attention_diagnostics(curves, cfg.seq_len,
                                       os.path.join(result_root, "figures", "attention_diagnostics.png"))

    raw = pd.DataFrame(rows)
    save_csv(raw, os.path.join(result_root, "diagnostics.csv"))
    save_csv(baselines, os.path.join(result_root, "diagnostics_baselines.csv"))

    summary = raw.groupby("Model")[SUMMARY_METRICS].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index().sort_values("ReturnRMSE_mean")
    summary.insert(1, "n_seeds", raw.groupby("Model").size().reindex(summary["Model"]).to_numpy())
    save_csv(summary.round(6), os.path.join(result_root, "diagnostics_summary.csv"))

    if attn_rows:
        save_csv(pd.DataFrame(attn_rows), os.path.join(result_root, "attention_diagnostics.csv"))
    else:
        log.warning("no checkpoints found; skipped attention diagnostics (pass --models)")

    log.info("diagnostics:\n%s\nbaselines:\n%s", summary.to_string(index=False), baselines.to_string(index=False))
    return summary, baselines
