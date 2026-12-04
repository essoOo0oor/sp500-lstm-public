"""Leakage and preprocessing checks on synthetic data (fast)."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sp500.config import V1
from sp500.data import (chronological_split, fit_scalers_and_transform, make_supervised_sequences,
                        prepare)


def synthetic(n=120, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-01", periods=n, freq="MS")
    price = 100 * np.exp(np.cumsum(rng.normal(0.005, 0.04, n)))
    return pd.DataFrame({"A": rng.normal(size=n), "SP500": price, "B": np.arange(n, dtype=float)}, index=idx)


@pytest.fixture
def cfg(tmp_path):
    return V1.with_dirs(tmp_path / "res", tmp_path / "models")


@pytest.mark.parametrize("horizon", [1, 3, 12])
def test_inputs_end_before_target(cfg, horizon):
    """Every input row is strictly earlier than the target month."""
    df = synthetic()
    c = replace(cfg, horizon=horizon)
    X, y, dates, base, cols, t = make_supervised_sequences(df, c)
    b_col = cols.index("B")  # column B holds the row number
    for k in range(len(X)):
        last_input_row = int(X[k, -1, b_col])
        target_row = df.index.get_loc(dates[k])
        assert last_input_row == target_row - horizon
        assert X[k, :, b_col].max() < target_row


@pytest.mark.parametrize("horizon", [1, 6])
def test_target_is_log_return_from_base(cfg, horizon):
    df = synthetic()
    c = replace(cfg, horizon=horizon)
    X, y, dates, base, cols, t = make_supervised_sequences(df, c)
    target_prices = df.loc[dates, "SP500"].to_numpy()
    np.testing.assert_allclose(y.ravel(), np.log(target_prices / base), rtol=1e-5, atol=1e-6)
    # base is the last input month's price
    np.testing.assert_allclose(base, X[:, -1, t], rtol=1e-6)


def test_split_is_chronological_and_complete(cfg):
    X, y, dates, base, _, _ = make_supervised_sequences(synthetic(), cfg)
    split = chronological_split(X, y, dates, base, cfg)
    tr, va, te = (split[k][2] for k in ("train", "val", "test"))
    assert len(tr) + len(va) + len(te) == len(X)
    assert tr.max() < va.min() and va.max() < te.min()


def test_scalers_fit_on_train_only(cfg):
    X, y, dates, base, _, _ = make_supervised_sequences(synthetic(), cfg)
    split = chronological_split(X, y, dates, base, cfg)
    _, xs, ys = fit_scalers_and_transform(split, cfg, save=False)
    X_tr, y_tr = split["train"][0], split["train"][1]
    np.testing.assert_allclose(xs.mean_, X_tr.reshape(-1, X_tr.shape[-1]).mean(axis=0), rtol=1e-5)
    np.testing.assert_allclose(ys.mean_, y_tr.mean(axis=0), rtol=1e-5)


def test_price_reconstruction(cfg, tmp_path):
    df = synthetic()
    path = tmp_path / "raw.csv"
    df.rename_axis("Date").to_csv(path)
    prep = prepare(replace(cfg, raw_path=str(path)))
    expected = df.loc[prep.test_dates, "SP500"].to_numpy()
    np.testing.assert_allclose(prep.y_test, expected, rtol=1e-4)


def test_only_target_drops_other_columns(cfg, tmp_path):
    path = tmp_path / "raw.csv"
    synthetic().rename_axis("Date").to_csv(path)
    prep = prepare(replace(cfg, raw_path=str(path)), only_target=True)
    assert prep.feature_cols == ["SP500"]
    assert prep.input_size == 1


def test_stationary_features_and_publication_lags(cfg):
    from sp500.data import build_features
    idx = pd.date_range("2000-01-01", periods=6, freq="MS")
    df = pd.DataFrame({"SP500": [100, 110, 121, 133.1, 146.41, 161.051],
                       "CPI": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                       "T10Y": [1.0, 1.5, 1.0, 2.0, 2.0, 3.0],
                       "VIX": [10.0, 20, 30, 40, 50, 60]}, index=idx)
    c = replace(cfg, transform="stationary", publication_lags=True)
    f = build_features(df, c)
    # SP500 -> log return, T10Y -> difference, VIX -> log level
    assert f["SP500"].iloc[-1] == pytest.approx(np.log(1.1))
    assert f.loc["2000-06-01", "T10Y"] == pytest.approx(1.0)
    assert f.loc["2000-06-01", "VIX"] == pytest.approx(np.log(60))
    # CPI is published a month late: the June row may only use May's CPI change.
    assert f.loc["2000-06-01", "CPI"] == pytest.approx(np.log(5 / 4))
    assert f.index[0] == pd.Timestamp("2000-03-01")   # diff + 1-month lag drop two rows


def test_date_split_keeps_v1_test_window():
    from sp500.config import PRESETS
    data = synthetic(317)[["SP500"]]
    for name, (c, _) in PRESETS.items():
        test_dates = prepare(c, df=data, save_scalers=False).test_dates
        assert (test_dates[0], test_dates[-1], len(test_dates)) == \
            (pd.Timestamp("2021-05-01"), pd.Timestamp("2026-05-01"), 61), name


def test_v2_presets_have_no_backfill(tmp_path):
    """With fill='ffill' the first row must already have every column observed."""
    from sp500.config import V2_3_1
    from sp500.data import load_raw_data
    raw = synthetic(30)
    raw.loc[raw.index[:3], "A"] = np.nan
    config = replace(V2_3_1, raw_path=_write_raw(tmp_path, raw))
    df = load_raw_data(config)
    for col in df.columns:
        assert raw[col].first_valid_index() <= df.index[0], col


def _write_raw(tmp_path, df):
    path = tmp_path / "raw.csv"
    df.rename_axis("Date").to_csv(path)
    return str(path)


def test_unobserved_trailing_target_month_is_not_filled(cfg, tmp_path):
    """A trailing month with no SP500 must be cut, not forward-filled into a fake target."""
    from sp500.data import load_raw_data
    df = synthetic(30)
    df.loc[df.index[-1], "SP500"] = np.nan
    out = load_raw_data(replace(cfg, raw_path=_write_raw(tmp_path, df), fill="ffill"))
    assert out.index[-1] == df.index[-2]
    assert out["SP500"].notna().all()
    out = load_raw_data(replace(cfg, raw_path=_write_raw(tmp_path, df)))      # v1 ffill+bfill path
    assert out.index[-1] == df.index[-2]


def test_gap_inside_target_raises(cfg, tmp_path):
    from sp500.data import load_raw_data
    df = synthetic(30)
    df.loc[df.index[10], "SP500"] = np.nan
    with pytest.raises(ValueError, match="2000-11"):
        load_raw_data(replace(cfg, raw_path=_write_raw(tmp_path, df)))
