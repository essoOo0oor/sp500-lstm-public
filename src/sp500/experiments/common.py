"""Shared training loop used by every experiment."""
import logging
import os

import pandas as pd
import torch

from ..config import ExperimentConfig
from ..data import Prepared, make_loader
from ..models import build_model
from ..train import predict_torch_model, set_seed, train_torch_model

log = logging.getLogger(__name__)


def train_models(prep: Prepared, cfg: ExperimentConfig, names, device, post, tag=""):
    """Train the named models on `prep`; return {name: post(name, model)}.

    `post` runs right after each model is trained (test-set inference). The
    timing matters for v1 reproducibility: every DataLoader iteration draws one
    number from torch's global RNG, and v1 ran inference before training the
    next model.

    cfg.reseed_per_model = False reproduces v1: the caller seeds once, then all
    models are built up front and trained one after another from the same RNG
    stream (so a model's result depends on the models before it).
    cfg.reseed_per_model = True gives each model a fresh seed and its own
    DataLoader generator, so results do not depend on which models run together.
    """
    X_tr, y_tr, _, _ = prep.scaled["train"]
    X_va, y_va, _, _ = prep.scaled["val"]
    val_loader = make_loader(X_va, y_va, cfg.batch_size, shuffle=False)
    prefix = f"{tag}_" if tag else ""

    trained = {}
    if not cfg.reseed_per_model:
        train_loader = make_loader(X_tr, y_tr, cfg.batch_size, shuffle=True)
        models = [(name, build_model(name, prep.input_size, cfg)) for name in names]
        for name, model in models:
            log.info("training %s%s", prefix, name)
            model, _, _ = train_torch_model(model, train_loader, val_loader, cfg, prefix + name, device)
            trained[name] = post(name, model)
        return trained

    for name in names:
        set_seed(cfg.seed)
        gen = torch.Generator().manual_seed(cfg.seed)
        train_loader = make_loader(X_tr, y_tr, cfg.batch_size, shuffle=True, generator=gen)
        model = build_model(name, prep.input_size, cfg)
        log.info("training %s%s", prefix, name)
        model, _, _ = train_torch_model(model, train_loader, val_loader, cfg, prefix + name, device)
        trained[name] = post(name, model)
    return trained


def predict(model, prep: Prepared, device):
    return predict_torch_model(model, prep.scaled["test"][0], prep.y_scaler, device)


def summarize(raw: pd.DataFrame, group_cols, metrics, sort_by=None):
    """Mean and sample std per group, rounded like the v1 summaries."""
    rows = []
    for keys, g in raw.groupby(group_cols):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_cols, keys))
        row["n_seeds"] = len(g)
        for m in metrics:
            if m in g:
                row[f"{m}_mean"] = round(float(g[m].mean()), 4)
                row[f"{m}_std"] = round(float(g[m].std(ddof=1)), 4)
        rows.append(row)
    out = pd.DataFrame(rows)
    if sort_by:
        out = out.sort_values(sort_by)
    return out


def save_csv(df: pd.DataFrame, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    log.info("saved %s", path)
