"""Experiment settings.

`V1` reproduces the original v1.0 experiments exactly (same RNG order).
`V1_1` is identical except that every model gets its own seed (roadmap 1-4).
"""
from dataclasses import dataclass, field, replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ExperimentConfig:
    raw_path: str = "data/raw/raw_data.csv"
    target_col: str = "SP500"
    date_col: str = "Date"
    seq_len: int = 12                  # input window (months)
    horizon: int = 1                   # forecast horizon (months)
    predict_log_return: bool = True    # True: predict log return, False: predict price level
    test_ratio: float = 0.2
    val_ratio: float = 0.15
    batch_size: int = 16
    epochs: int = 300
    patience: int = 20
    lr: float = 1e-3
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    seed: int = 42
    # v1 seeded once per run, so each model's initialisation depended on the
    # models built before it. True re-seeds right before every model.
    reseed_per_model: bool = False
    # --- preprocessing (Stage 3). Defaults reproduce v1. ---
    drop_cols: list = field(default_factory=list)   # columns removed before anything else
    fill: str = "ffill_bfill"          # "ffill_bfill" (v1, leaks future values) or "ffill"
    transform: str = "none"            # "none" (raw levels) or "stationary" (roadmap 3-3)
    publication_lags: bool = False     # shift macro series by their release delay (roadmap 3-4)
    val_start: str = ""                # if set (with test_start), split by target date
    test_start: str = ""
    model_dir: str = "output/models"
    result_dir: str = "output/results"
    figure_dir: str = "output/results/figures"

    def with_dirs(self, result_dir, model_dir):
        """Copy with result/model/figure folders pointed somewhere else."""
        result_dir = str(result_dir)
        return replace(
            self,
            result_dir=result_dir,
            model_dir=str(model_dir),
            figure_dir=str(Path(result_dir) / "figures"),
        )


# Frozen v1.0 settings. Do not edit: tests compare against output/results_v1/.
V1 = ExperimentConfig()

# v1 settings with independent per-model seeding.
V1_1 = replace(V1, reseed_per_model=True)

# Variables that start after 2000-08 and were back-filled with future values in v1.
LATE_STARTERS = ["OVX", "GDX", "GLD", "TIPS_10Y", "Fed_Assets"]

# Stage 3 presets are cumulative: each adds one change on top of the previous one.
# Split boundaries are fixed by date so all of them share v1's test window (2021-05 to 2026-05).
_V2_BASE = replace(V1_1, val_start="2018-05-01", test_start="2021-05-01")
V2_3_1 = replace(_V2_BASE, drop_cols=list(LATE_STARTERS), fill="ffill")          # no bfill
V2_3_3 = replace(V2_3_1, transform="stationary")                                 # + stationary inputs
V2_3_4 = replace(V2_3_3, publication_lags=True)                                  # + release lags

PRESETS = {
    "v1": (V1, "output/results_v1"),
    "v1.1": (V1_1, "output/results_v1.1"),
    "v2-3.1": (V2_3_1, "output/results_v2/3-1"),
    "v2-3.3": (V2_3_3, "output/results_v2/3-3"),
    "v2-3.4": (V2_3_4, "output/results_v2/3-4"),
}

DEFAULT_SEEDS = [42, 1, 2, 3, 4]
