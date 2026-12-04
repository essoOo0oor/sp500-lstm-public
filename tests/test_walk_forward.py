"""Time-boundary checks for the 1-month walk-forward (synthetic data, fast)."""
import json

import numpy as np
import pandas as pd
import pytest

from sp500.cli import main
from sp500.experiments.walk_forward import (INPUT_COLUMNS, MODELS, load_monthly, make_features,
                                            run_walk_forward, summarize)


def synthetic(n=320, seed=0):
    """Monthly 2000-01 .. 2026-08 with the input columns plus one macro column."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-01", periods=n, freq="MS")

    def walk(start, scale):
        return start * np.exp(np.cumsum(rng.normal(0.004, scale, n)))

    return pd.DataFrame({
        "SP500": walk(1400, 0.04), "NASDAQ": walk(4000, 0.06), "VIX": 20 * np.exp(rng.normal(0, 0.3, n)),
        "DXY": walk(100, 0.02), "T10Y": 4 + rng.normal(0, 0.3, n), "T2Y": 3 + rng.normal(0, 0.3, n),
        "CPI": walk(170, 0.003),
    }, index=idx)


def perturb_from(df, month, seed=99):
    """Replace every value from `month` (inclusive) on."""
    out = df.copy()
    rng = np.random.default_rng(seed)
    mask = out.index >= pd.Timestamp(month)
    out.loc[mask] = out.loc[mask] * np.exp(rng.normal(0, 0.2, (mask.sum(), out.shape[1])))
    return out


@pytest.fixture(scope="module")
def base():
    return run_walk_forward(synthetic())


def test_features_for_a_target_month_use_only_earlier_months():
    df = synthetic()
    month = pd.Timestamp("2015-06-01")
    X, y = make_features(df)
    X2, y2 = make_features(perturb_from(df, month))
    pd.testing.assert_frame_equal(X.loc[:month], X2.loc[:month])
    assert y.loc[month] != y2.loc[month]
    assert y.loc[month] == pytest.approx(np.log(df.SP500.loc[month] / df.SP500.loc["2015-05-01"]))


def test_default_window_is_2012_01_to_2021_04(base):
    preds, _ = base
    assert preds.index[0] == pd.Timestamp("2012-01-01")
    assert preds.index[-1] == pd.Timestamp("2021-04-01")
    assert len(preds) == 112


def test_data_after_the_end_month_has_no_effect(base):
    preds, refits = run_walk_forward(perturb_from(synthetic(), "2021-05-01"))
    pd.testing.assert_frame_equal(preds, base[0])
    pd.testing.assert_frame_equal(refits, base[1])


@pytest.mark.parametrize("month", ["2013-01-01", "2016-07-01"])
def test_changing_the_future_does_not_change_earlier_predictions(base, month):
    preds, _ = run_walk_forward(perturb_from(synthetic(), month))
    cols = list(MODELS) + ["RidgeAlpha", "TrainEnd"]
    pd.testing.assert_frame_equal(preds.loc[:month, cols], base[0].loc[:month, cols])
    # and the check is not vacuous: later forecasts do react
    later = preds.index > pd.Timestamp(month)
    assert not np.allclose(preds.loc[later, "Ridge"], base[0].loc[later, "Ridge"])
    assert not np.allclose(preds.loc[later, "HistMean"], base[0].loc[later, "HistMean"])


def test_coefficients_are_refit_once_a_year_on_data_before_the_block(base):
    preds, refits = base
    for year, block in preds.groupby(preds.index.year):
        assert (block["TrainEnd"] == pd.Timestamp(f"{year - 1}-12-01")).all()
    assert list(refits.index) == list(pd.date_range("2012-01-01", "2021-01-01", freq="YS"))
    # data that arrives inside a year moves that year's inputs, not its coefficients
    _, refits2 = run_walk_forward(perturb_from(synthetic(), "2014-03-01"))
    pd.testing.assert_frame_equal(refits2.loc[:"2014-01-01"], refits.loc[:"2014-01-01"])


def test_inputs_are_updated_every_month_with_fixed_coefficients(base):
    preds, refits = base
    df = synthetic()
    _, y = make_features(df)
    r = refits.loc["2013-01-01"]
    year = preds.loc["2013-01-01":"2013-12-01"]
    expected = r["AR1_const"] + r["AR1_slope"] * y.shift(1).loc[year.index]
    np.testing.assert_allclose(year["AR1"], expected)
    assert year["Ridge"].nunique() == 12


def test_ar1_matches_ols_on_the_training_months(base):
    _, refits = base
    _, y = make_features(synthetic())
    y = y.dropna()
    lag = y.shift(1).loc[:"2011-12-01"].dropna()
    slope, const = np.polyfit(lag, y.loc[lag.index], 1)
    r = refits.loc["2012-01-01"]
    assert r["AR1_slope"] == pytest.approx(slope)
    assert r["AR1_const"] == pytest.approx(const)
    assert r["n_AR1"] == len(lag) == 142
    assert r["n_Ridge"] == 131          # 12-month momentum starts the Ridge sample at 2001-02


def test_histmean_expands_every_month(base):
    preds, _ = base
    returns = np.log(synthetic().SP500).diff().dropna()
    for month in ["2012-01-01", "2012-02-01", "2021-04-01"]:
        expected = returns[returns.index < pd.Timestamp(month)].mean()
        assert preds.loc[month, "HistMean"] == pytest.approx(expected)


def test_all_models_are_scored_on_the_same_months(base):
    preds, _ = base
    assert not preds[["Actual", *MODELS]].isna().any().any()
    s = summarize(preds).set_index("Model")
    assert list(s.index) == list(MODELS)
    assert (s["N"] == len(preds)).all()
    assert s.loc["HistMean", "R2_OS(%)"] == pytest.approx(0)
    sse = lambda col: float(((preds["Actual"] - preds[col]) ** 2).sum())
    assert s.loc["ZeroReturn", "R2_OS(%)"] == pytest.approx((1 - sse("ZeroReturn") / sse("HistMean")) * 100)
    assert s.loc["Ridge", "ReturnRMSE"] == pytest.approx(np.sqrt(sse("Ridge") / len(preds)))
    assert np.isnan(s.loc["ZeroReturn", "DirectionAcc(%)"])


def test_macro_columns_are_not_inputs(base):
    assert "CPI" not in INPUT_COLUMNS
    preds, _ = run_walk_forward(synthetic().drop(columns=["CPI"]))
    pd.testing.assert_frame_equal(preds, base[0])


def test_too_few_initial_observations_is_an_error():
    with pytest.raises(ValueError, match="training observations"):
        run_walk_forward(synthetic(), start="2010-01")


def test_end_month_missing_from_data_is_an_error():
    with pytest.raises(ValueError, match="2021-04"):
        run_walk_forward(synthetic().loc[:"2020-12-01"])


@pytest.mark.parametrize("damage", ["nan", "dropped_row", "missing_column", "non_positive"])
def test_unusable_inputs_are_rejected_not_filled(damage):
    df = synthetic()
    if damage == "nan":
        df.loc["2008-03-01", "VIX"] = np.nan
    elif damage == "dropped_row":
        df = df.drop(pd.Timestamp("2008-03-01"))
    elif damage == "missing_column":
        df = df.drop(columns=["DXY"])
    else:
        df.loc["2008-03-01", "DXY"] = 0.0
    with pytest.raises(ValueError):
        run_walk_forward(df)


def test_cli_writes_predictions_summary_and_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = tmp_path / "raw.csv"
    synthetic().rename_axis("Date").to_csv(raw, encoding="utf-8-sig")
    assert load_monthly(raw).index[0] == pd.Timestamp("2000-01-01")
    out = tmp_path / "output/reproduced/walk-forward"
    assert main(["-q", "walk-forward", "--raw", str(raw)]) == 0
    assert not (tmp_path / "output/results_v2").exists()
    preds = pd.read_csv(out / "predictions.csv", encoding="utf-8-sig")
    assert preds["Target"].iloc[0] == "2012-01" and preds["Target"].iloc[-1] == "2021-04"
    assert preds["Origin"].iloc[0] == "2011-12" and preds["TrainEnd"].iloc[0] == "2011-12"
    assert list(pd.read_csv(out / "summary.csv", encoding="utf-8-sig")["Model"]) == list(MODELS)
    assert (out / "refits.csv").exists()
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["start"] == "2012-01" and run["end"] == "2021-04" and run["refit_every"] == 12
    assert run["includes_seen_months"] is False


@pytest.mark.parametrize("month", ["2014-06-01", "2014-12-01"])    # mid-block, and just before a refit
def test_last_month_rates_do_not_reach_the_next_forecast(base, month):
    """Yields are used with one extra month of delay: the forecast for t sees t-2 at the latest."""
    month = pd.Timestamp(month)
    after_next, two_after = month + pd.DateOffset(months=1), month + pd.DateOffset(months=2)
    df = synthetic()
    df.loc[month, "T10Y"] += 3.0
    df.loc[month, "T2Y"] -= 2.0
    rates = ["term_spread", "t10y_diff_1"]

    X, _ = make_features(df)
    X0, _ = make_features(synthetic())
    pd.testing.assert_series_equal(X.loc[after_next, rates], X0.loc[after_next, rates])
    assert not np.allclose(X.loc[two_after, rates], X0.loc[two_after, rates])

    preds, _ = run_walk_forward(df)
    assert preds.loc[after_next, "Ridge"] == base[0].loc[after_next, "Ridge"]
    assert preds.loc[two_after, "Ridge"] != base[0].loc[two_after, "Ridge"]
