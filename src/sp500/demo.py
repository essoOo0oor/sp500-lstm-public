"""Fictional monthly inputs shared by the CLI example and dashboard."""

import numpy as np
import pandas as pd

DEMO_SEED = 42


def make_synthetic_data():
    rng = np.random.default_rng(DEMO_SEED)
    months = pd.date_range("2000-01-01", "2021-04-01", freq="MS", name="Date")

    def series(initial, volatility):
        return initial * np.exp(np.cumsum(rng.normal(0.004, volatility, len(months))))

    return pd.DataFrame(
        {
            "SP500": series(100, 0.04),
            "NASDAQ": series(100, 0.06),
            "VIX": 20 * np.exp(rng.normal(0, 0.3, len(months))),
            "DXY": series(100, 0.02),
            "T10Y": rng.normal(4, 0.3, len(months)),
            "T2Y": rng.normal(3, 0.3, len(months)),
        },
        index=months,
    )
