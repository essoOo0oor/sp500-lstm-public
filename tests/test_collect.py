"""Data collection safety rules (no network)."""
import pandas as pd
import pytest

from sp500 import collect as C


def frame(cols, months):
    idx = pd.date_range("2026-01-01", periods=months, freq="MS")
    return pd.DataFrame({c: range(months) for c in cols}, index=idx, dtype=float)


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.setattr(C, "PROJECT_ROOT", C.PROJECT_ROOT / "does-not-exist")
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    with pytest.raises(C.CollectionError):
        C.get_fred_api_key()


def test_placeholder_api_key_raises(monkeypatch):
    monkeypatch.setattr(C, "PROJECT_ROOT", C.PROJECT_ROOT / "does-not-exist")
    monkeypatch.setenv("FRED_API_KEY", "your_fred_api_key_here")
    with pytest.raises(C.CollectionError):
        C.get_fred_api_key()


def test_missing_variable_raises():
    fred = frame(list(C.FRED_SERIES), 4)
    yahoo = frame([c for c in C.YAHOO_TICKERS if c != "OVX"], 4)
    with pytest.raises(C.CollectionError, match="OVX"):
        C.combine([fred, yahoo], today="2026-06-15")


def test_unfinished_month_is_dropped():
    fred = frame(list(C.FRED_SERIES), 6)     # 2026-01 .. 2026-06
    yahoo = frame(list(C.YAHOO_TICKERS), 6)
    df = C.combine([fred, yahoo], today="2026-06-15")
    assert df.index.max() == pd.Timestamp("2026-05-01")
    assert list(df.columns) == C.EXPECTED_COLUMNS


def test_snapshot_never_overwrites_v1(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "PROJECT_ROOT", tmp_path)
    df = C.combine([frame(list(C.FRED_SERIES), 3), frame(list(C.YAHOO_TICKERS), 3)], today="2026-06-15")
    path = C.save_snapshot(df, save_dir=tmp_path, today="2026-06-15")
    assert path.endswith("raw_data_20260615.csv")
    info = (tmp_path / "raw_data_20260615_info.txt").read_text(encoding="utf-8")
    assert "csv_path: raw_data_20260615.csv" in info   # relative, no user folders


def test_daily_to_month_end_has_no_gaps():
    """Irregular daily dates still give exactly one value per month (roadmap 3-2)."""
    days = pd.to_datetime(["2026-01-02", "2026-01-30", "2026-02-27", "2026-03-02", "2026-03-31"])
    daily = pd.DataFrame({"Gold": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=days)
    m = C.to_month_end(daily)
    assert list(m.index) == list(pd.date_range("2026-01-01", periods=3, freq="MS"))
    assert m["Gold"].tolist() == [2.0, 3.0, 5.0]
    assert C.gaps_after_start(m) == {"Gold": 0}


def test_end_is_exclusive_for_every_source():
    """end=2026-06-01 stops at 2026-05 even if FRED returns a 2026-06-01 row."""
    assert C.fred_observation_end("2026-06-01") == "2026-05-31"
    fred = frame(list(C.FRED_SERIES), 6)      # 2026-01 .. 2026-06 (FRED dates by reference month)
    yahoo = frame(list(C.YAHOO_TICKERS), 5)   # 2026-01 .. 2026-05
    df = C.combine([fred, yahoo], today="2026-12-03", end="2026-06-01")
    assert df.index.max() == pd.Timestamp("2026-05-01")
    assert df.notna().all().all()             # no FRED-only row with empty SP500


def test_without_end_fred_only_month_would_survive():
    fred = frame(list(C.FRED_SERIES), 6)
    yahoo = frame(list(C.YAHOO_TICKERS), 5)
    df = C.combine([fred, yahoo], today="2026-12-03")
    assert df.index.max() == pd.Timestamp("2026-06-01") and df.loc["2026-06-01", "SP500"] != df.loc["2026-06-01", "SP500"]
