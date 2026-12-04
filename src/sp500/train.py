"""Training and inference helpers."""
import logging
import os
import random
from dataclasses import asdict

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import ExperimentConfig
from .plots import plot_learning_curve

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:  # pragma: no cover
    from sklearn.ensemble import GradientBoostingRegressor
    HAS_XGBOOST = False

log = logging.getLogger(__name__)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_torch_model(model, train_loader, val_loader, cfg: ExperimentConfig, model_name: str, device):
    """AdamW + ReduceLROnPlateau + early stopping on validation loss.
    Restores the best checkpoint before returning."""
    os.makedirs(cfg.model_dir, exist_ok=True)
    os.makedirs(cfg.result_dir, exist_ok=True)
    os.makedirs(cfg.figure_dir, exist_ok=True)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)

    best_val = np.inf
    best_path = os.path.join(cfg.model_dir, f"{model_name}.pt")
    history = []
    wait = 0

    model.to(device)
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_losses.append(criterion(model(xb), yb).item())

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val:
            best_val = val_loss
            wait = 0
            torch.save({"model_state_dict": model.state_dict(), "config": asdict(cfg)}, best_path)
        else:
            wait += 1
            if wait >= cfg.patience:
                break

        if epoch == 1 or epoch % 20 == 0:
            log.info("%-32s epoch %03d | train %.5f | val %.5f", model_name, epoch, train_loss, val_loss)

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(os.path.join(cfg.result_dir, f"history_{model_name}.csv"), index=False, encoding="utf-8-sig")
    plot_learning_curve(hist_df, model_name, cfg)

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, hist_df, best_path


def _batches(X, batch_size=64):
    return DataLoader(torch.tensor(X, dtype=torch.float32), batch_size=batch_size, shuffle=False)


def predict_torch_model(model, X, y_scaler, device):
    """Predictions in target units (inverse-scaled)."""
    model.eval()
    preds = []
    with torch.no_grad():
        for xb in _batches(X):
            preds.append(model(xb.to(device)).detach().cpu().numpy())
    return y_scaler.inverse_transform(np.vstack(preds)).reshape(-1)


def get_attention_weights(model, X, device):
    """Per-sample attention weights, shape (n_samples, seq_len)."""
    model.eval()
    out = []
    with torch.no_grad():
        for xb in _batches(X):
            _, w = model(xb.to(device), return_attention=True)
            out.append(w.cpu().numpy())
    return np.vstack(out)


def get_lstm_features(model, X, device):
    """LagAware context features and attention weights."""
    model.eval()
    feats, attns = [], []
    with torch.no_grad():
        for xb in _batches(X):
            feat, attn = model.extract_features(xb.to(device), return_attention=True)
            feats.append(feat.cpu().numpy())
            attns.append(attn.cpu().numpy())
    return np.vstack(feats), np.vstack(attns)


def train_xgboost_on_lag_features(lag_model, scaled_data, cfg: ExperimentConfig, device):
    """XGBoost on LagAware features from train+val (roadmap 4-6 lists the known issues)."""
    X_train, y_train, _, _ = scaled_data["train"]
    X_val, y_val, _, _ = scaled_data["val"]

    train_feat, _ = get_lstm_features(lag_model, X_train, device)
    val_feat, _ = get_lstm_features(lag_model, X_val, device)

    Xgb_train = np.vstack([train_feat, val_feat])
    ygb_train = np.vstack([y_train, y_val]).reshape(-1)

    if HAS_XGBOOST:
        xgb = XGBRegressor(
            n_estimators=200,
            max_depth=2,
            learning_rate=0.02,
            subsample=0.7,
            colsample_bytree=0.7,
            reg_lambda=2.0,
            min_child_weight=5,
            objective="reg:squarederror",
            random_state=cfg.seed,
        )
        model_label = "XGBRegressor"
    else:  # pragma: no cover
        xgb = GradientBoostingRegressor(random_state=cfg.seed)
        model_label = "GradientBoostingRegressor_fallback"

    xgb.fit(Xgb_train, ygb_train)
    path = os.path.join(cfg.model_dir, "LagAwareAttentionLSTM_XGBoost.pkl")
    joblib.dump({"model": xgb, "type": model_label}, path)
    return xgb, path


def predict_lag_xgb(lag_model, xgb, X, y_scaler, device):
    feat, attn = get_lstm_features(lag_model, X, device)
    pred = y_scaler.inverse_transform(xgb.predict(feat).reshape(-1, 1)).reshape(-1)
    return pred, attn
