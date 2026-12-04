"""Time-boundary checks for the Attention LSTM walk-forward (synthetic data, tiny training)."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sp500.cli import main
from sp500.experiments import walk_forward_lstm as wfl
from sp500.experiments.walk_forward import MODELS, make_features, run_walk_forward
from sp500.metrics import return_metrics

from test_walk_forward import perturb_from, synthetic

# Same code path as the real settings, small enough to train in a test.
TINY = replace(wfl.LSTM_CFG, hidden_size=8, epochs=3, patience=2)
END = "2013-12"            # two refit blocks: 2012 and 2013
SEEDS = [42, 1]
COLS = ["AttentionLSTM_seed42", "AttentionLSTM_seed1"]


def run(df, seeds=SEEDS, end=END):
    return wfl.run_lstm_walk_forward(df, seeds=seeds, end=end, cfg=TINY)


@pytest.fixture(scope="module")
def base():
    return run(synthetic())


def test_settings_are_the_existing_defaults():
    c = wfl.LSTM_CFG
    assert (c.seq_len, c.hidden_size, c.num_layers, c.dropout) == (12, 64, 2, 0.2)
    assert (c.lr, c.batch_size, c.epochs, c.patience, c.val_ratio) == (1e-3, 16, 300, 20, 0.15)
    assert wfl.DEFAULT_SEEDS == [42, 1, 2, 3, 4]


def test_window_for_a_month_is_the_ridge_features_of_the_last_12_months():
    df = synthetic()
    X, y = make_features(df)
    windows, targets, months = wfl.make_windows(X, y, seq_len=12)
    assert months[0] == pd.Timestamp("2002-01-01")      # 12 complete feature rows from 2001-02
    k = months.get_loc(pd.Timestamp("2015-06-01"))
    np.testing.assert_allclose(windows[k], X.loc["2014-07-01":"2015-06-01"], rtol=1e-6)
    assert targets[k, 0] == pytest.approx(y.loc["2015-06-01"], rel=1e-6)
    # nothing dated in the target month or later reaches the window
    changed, _, _ = wfl.make_windows(*make_features(perturb_from(df, "2015-06-01")), seq_len=12)
    np.testing.assert_array_equal(windows[k], changed[k])


def test_refit_sample_boundaries(base):
    _, training = base
    first = training[(training["Seed"] == 42) & (training["FirstTarget"] == "2012-01-01")].iloc[0]
    assert (first["n_train"], first["n_val"]) == (102, 18)
    assert first["TrainFirst"] == pd.Timestamp("2002-01-01")
    assert first["TrainLast"] == pd.Timestamp("2010-06-01")
    assert first["ValFirst"] == pd.Timestamp("2010-07-01")
    assert first["TrainEnd"] == pd.Timestamp("2011-12-01")      # last validation label
    assert (training["TrainEnd"] < training["FirstTarget"]).all()
    assert len(training) == 2 * len(SEEDS)


@pytest.mark.parametrize("month", ["2012-07-01", "2013-01-01"])
def test_changing_the_future_does_not_change_earlier_forecasts(base, month):
    preds, training = run(perturb_from(synthetic(), month))
    np.testing.assert_array_equal(preds.loc[:month, COLS], base[0].loc[:month, COLS])
    # refits whose forecasts start by `month` were trained and early-stopped identically
    old = base[1]
    pd.testing.assert_frame_equal(training[training["FirstTarget"] <= month], old[old["FirstTarget"] <= month])
    later = preds.index > pd.Timestamp(month)
    assert not np.allclose(preds.loc[later, COLS], base[0].loc[later, COLS])


def test_baselines_and_months_are_those_of_the_baseline_walk_forward(base):
    preds, _ = base
    plain, _ = run_walk_forward(synthetic(), end=END)
    pd.testing.assert_frame_equal(preds[plain.columns], plain)
    assert not preds[COLS].isna().any().any()


def test_a_seed_gives_the_same_forecasts_whatever_runs_with_it(base):
    alone, _ = run(synthetic(), seeds=[1])
    np.testing.assert_array_equal(alone["AttentionLSTM_seed1"], base[0]["AttentionLSTM_seed1"])
    assert not np.allclose(base[0][COLS[0]], base[0][COLS[1]])


def test_summary_reports_the_mean_and_spread_of_per_seed_scores(base):
    preds, _ = base
    summary, seed_metrics = wfl.summarize_lstm(preds, SEEDS)
    scores = [return_metrics(preds["Actual"], preds[c], preds["HistMean"].to_numpy()) for c in COLS]
    assert list(seed_metrics["Seed"]) == SEEDS
    assert list(summary["Model"]) == [*MODELS, "Attention_LSTM"]
    row = summary.set_index("Model").loc["Attention_LSTM"]
    for key in ["ReturnRMSE", "R2_OS(%)"]:
        values = [s[key] for s in scores]
        assert row[key] == pytest.approx(np.mean(values))
        assert row[f"{key}_std"] == pytest.approx(np.std(values, ddof=1))
    assert row["n_seeds"] == 2
    assert (summary["N"] == len(preds)).all()


def test_cli_writes_its_own_files(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(wfl, "LSTM_CFG", TINY)
    raw = tmp_path / "raw.csv"
    synthetic().rename_axis("Date").to_csv(raw, encoding="utf-8-sig")
    out = tmp_path / "output/reproduced/walk-forward-lstm"
    assert main(["-q", "walk-forward-lstm", "--raw", str(raw), "--start", "2021-04",
                 "--end", "2021-05", "--seeds", "42"]) == 0
    assert not (tmp_path / "output/results_v2").exists()
    assert "passes the comparison cutoff" in caplog.text
    assert {p.name for p in out.iterdir()} == {
        "predictions.csv", "summary.csv", "seed_metrics.csv", "training.csv", "run.json"}
    preds = pd.read_csv(out / "predictions.csv", encoding="utf-8-sig")
    assert list(preds["Target"]) == ["2021-04", "2021-05"]
    info = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert info["seeds"] == [42]
    assert info["includes_seen_months"] is True
    assert info["torch"] and info["device"] and info["torch_threads"] == 1
