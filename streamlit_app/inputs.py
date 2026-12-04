"""Original dashboard catalog and additional fictional preview series."""

import numpy as np

from sp500.demo import DEMO_SEED, make_synthetic_data

CATEGORIES = {
    "rates": "Rates & Policy",
    "inflation": "Inflation",
    "monetary": "Monetary & Macro",
    "equity": "Equity",
    "commodity": "Commodities",
    "volatility": "Volatility & FX",
}
FEATURES = {
    "FedRate": ("Fed Funds Rate", "rates"),
    "Fed_Assets": ("Fed Total Assets", "monetary"),
    "T10Y": ("10Y Treasury", "rates"),
    "T2Y": ("2Y Treasury", "rates"),
    "CPI": ("CPI", "inflation"),
    "M2": ("M2 Money Supply", "monetary"),
    "CaseShiller": ("Case-Shiller HPI", "monetary"),
    "TIPS_10Y": ("10Y TIPS (Real)", "inflation"),
    "PPI": ("PPI", "inflation"),
    "NASDAQ": ("NASDAQ Composite", "equity"),
    "Unemployment": ("Unemployment Rate", "monetary"),
    "Gold": ("Gold Futures", "commodity"),
    "WTI": ("WTI Crude", "commodity"),
    "DXY": ("Dollar Index", "volatility"),
    "SP500": ("S&P 500", "equity"),
    "VIX": ("VIX", "volatility"),
    "OVX": ("Oil VIX", "volatility"),
    "GLD": ("Gold ETF (GLD)", "commodity"),
    "GDX": ("Gold Miners (GDX)", "commodity"),
    "Silver": ("Silver Futures", "commodity"),
}


def label(column):
    return FEATURES[column][0]


def make_overview_data():
    data = make_synthetic_data()
    rng = np.random.default_rng(DEMO_SEED + 1)
    months = len(data)
    for column, (_, category) in FEATURES.items():
        if column in data:
            continue
        if column in {"FedRate", "TIPS_10Y", "Unemployment", "OVX"}:
            center = {"FedRate": 3, "TIPS_10Y": 1.5, "Unemployment": 5, "OVX": 30}[column]
            noise = rng.normal(0, 0.12, months)
            data[column] = center * np.exp(noise)
        else:
            scale = 0.045 if category == "commodity" else 0.008
            data[column] = 100 * np.exp(np.cumsum(rng.normal(0.003, scale, months)))
    return data[list(FEATURES)]
