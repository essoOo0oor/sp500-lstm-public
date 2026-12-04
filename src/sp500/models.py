"""Model definitions. Every model maps (batch, seq_len, n_features) -> (batch, 1)."""
import torch
import torch.nn as nn

from .config import ExperimentConfig


class VanillaLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last)


class AttentionLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.attn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x, return_attention=False):
        out, _ = self.lstm(x)
        score = self.attn(out).squeeze(-1)
        weight = torch.softmax(score, dim=1)
        context = torch.sum(out * weight.unsqueeze(-1), dim=1)
        pred = self.head(context)
        if return_attention:
            return pred, weight
        return pred


class LagAwareAttentionLSTM(nn.Module):
    """
    Lag-aware attention LSTM.
    A learnable lag embedding E is added to the LSTM outputs when scoring
    attention (score = attn(h + E)); the context is still the weighted sum of h.
    """
    def __init__(self, input_size, seq_len=24, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.seq_len = seq_len
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.lag_embedding = nn.Embedding(seq_len, hidden_size)
        self.attn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )
        self.feature_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.pred_head = nn.Linear(hidden_size, 1)

    def extract_features(self, x, return_attention=False):
        out, _ = self.lstm(x)
        lag_ids = torch.arange(self.seq_len, device=x.device).unsqueeze(0).expand(x.size(0), -1)
        lag_emb = self.lag_embedding(lag_ids)
        lag_aware = out + lag_emb
        score = self.attn(lag_aware).squeeze(-1)
        weight = torch.softmax(score, dim=1)
        context = torch.sum(out * weight.unsqueeze(-1), dim=1)
        feat = self.feature_head(context)
        if return_attention:
            return feat, weight
        return feat

    def forward(self, x, return_attention=False):
        if return_attention:
            feat, weight = self.extract_features(x, return_attention=True)
            return self.pred_head(feat), weight
        feat = self.extract_features(x)
        return self.pred_head(feat)


class TFTStyleTransformer(nn.Module):
    """
    Simplified Transformer encoder used as a comparison model.
    Not the full Temporal Fusion Transformer (pytorch-forecasting).
    """
    def __init__(self, input_size, seq_len=24, d_model=64, nhead=4, num_layers=2, dropout=0.2):
        super().__init__()
        self.input_proj = nn.Linear(input_size, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x):
        z = self.input_proj(x) + self.pos_embedding[:, :x.size(1), :]
        z = self.encoder(z)
        pooled = self.pool(z.transpose(1, 2)).squeeze(-1)
        return self.head(pooled)


MODEL_NAMES = ["Vanilla_LSTM", "Attention_LSTM", "LagAware_Attention_LSTM", "TFT_Style_Transformer"]

CATEGORY = {
    "Vanilla_LSTM": "DL Baseline",
    "Attention_LSTM": "Improved DL",
    "LagAware_Attention_LSTM": "Proposed Backbone",
    "TFT_Style_Transformer": "SOTA Comparison",
    "LagAware_Attention_LSTM_XGBoost": "Proposed Model",
}


def model_category(name: str) -> str:
    return CATEGORY.get(name, "Other")


def build_model(name, input_size, cfg: ExperimentConfig):
    if name == "Vanilla_LSTM":
        return VanillaLSTM(input_size, cfg.hidden_size, cfg.num_layers, cfg.dropout)
    if name == "Attention_LSTM":
        return AttentionLSTM(input_size, cfg.hidden_size, cfg.num_layers, cfg.dropout)
    if name == "LagAware_Attention_LSTM":
        return LagAwareAttentionLSTM(input_size, cfg.seq_len, cfg.hidden_size, cfg.num_layers, cfg.dropout)
    if name == "TFT_Style_Transformer":
        return TFTStyleTransformer(input_size, cfg.seq_len, cfg.hidden_size, nhead=4,
                                   num_layers=cfg.num_layers, dropout=cfg.dropout)
    raise ValueError(f"Unknown model: {name}")
