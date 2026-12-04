"""Collect FRED + Yahoo Finance series into a monthly snapshot.

Safety rules (roadmap 1-5):
- No API key or any series missing -> raise; never fall back to fake data.
- The month in progress is dropped (its values are not month-end values yet).
- Output goes to data/raw/raw_data_YYYYMMDD.csv, so the v1 snapshot
  (data/raw/raw_data.csv) is never overwritten.
"""
import logging
import os
import time
from datetime import date, timedelta

import pandas as pd

from .config import PROJECT_ROOT

log = logging.getLogger(__name__)

START_DATE = "2000-01-01"

# FRED (11). Excluded: GDP (quarterly), PPI_Core (too many gaps), two oil series (IDs retired).
FRED_SERIES = {
    "FedRate":      "FEDFUNDS",
    "Fed_Assets":   "WALCL",
    "T10Y":         "DGS10",
    "T2Y":          "DGS2",
    "CPI":          "CPIAUCSL",
    "M2":           "M2SL",
    "CaseShiller":  "CSUSHPISA",
    "TIPS_10Y":     "DFII10",
    "PPI":          "PPIACO",
    "NASDAQ":       "NASDAQCOM",
    "Unemployment": "UNRATE",
}

# Yahoo Finance (9). Bitcoin excluded (data only from 2014).
YAHOO_TICKERS = {
    "Gold":   "GC=F",
    "WTI":    "CL=F",
    "DXY":    "DX-Y.NYB",
    "SP500":  "^GSPC",
    "VIX":    "^VIX",
    "OVX":    "^OVX",
    "GLD":    "GLD",
    "GDX":    "GDX",
    "Silver": "SI=F",
}

EXPECTED_COLUMNS = list(FRED_SERIES) + list(YAHOO_TICKERS)


class CollectionError(RuntimeError):
    pass


def fred_observation_end(end):
    """FRED's `observation_end` is inclusive, but `end` is exclusive everywhere else
    (Yahoo, `combine`), so pass the day before. end="2026-06-01" must not return the
    2026-06-01 row (June's reference month)."""
    return (pd.Timestamp(end) - timedelta(days=1)).strftime("%Y-%m-%d")


def get_fred_api_key():
    try:
        from dotenv import load_dotenv
        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        pass
    key = os.getenv("FRED_API_KEY", "").strip()
    if not key or key == "your_fred_api_key_here":
        raise CollectionError("FRED_API_KEY is not set. Copy .env.example to .env and add your key.")
    return key


def collect_fred(api_key, start, end, pause=2.0, max_retries=4):
    from fredapi import Fred

    fred = Fred(api_key=api_key)
    data, failed = {}, []
    for name, sid in FRED_SERIES.items():
        for attempt in range(max_retries):
            try:
                data[name] = fred.get_series(sid, observation_start=start, observation_end=fred_observation_end(end))
                log.info("FRED %s (%s): %d rows", name, sid, len(data[name]))
                break
            except Exception as e:  # noqa: BLE001 - fredapi raises plain ValueError/HTTPError
                msg = str(e)
                if "Too Many Requests" in msg or "Exceeded Rate Limit" in msg or "429" in msg:
                    wait = pause * (attempt + 1) * 5
                    log.warning("FRED %s: rate limited, retrying in %.0fs (%d/%d)", name, wait, attempt + 1, max_retries)
                    time.sleep(wait)
                    continue
                log.error("FRED %s: %s", name, e)
                break
        if name not in data:
            failed.append(name)
        time.sleep(pause)
    if failed:
        raise CollectionError(f"FRED series failed: {failed}")
    df = pd.DataFrame(data)
    df.index = pd.to_datetime(df.index)
    return df.resample("MS").last()


def collect_yahoo(start, end):
    """Daily closes resampled to the last trading day of each month (roadmap 3-2).

    Yahoo's monthly bars for futures (GC=F, CL=F, SI=F) have irregular dates: some months
    get two bars and others none, which left 46 empty months in the v1 snapshot.
    Building month-end values from daily data avoids that for every ticker.
    """
    import yfinance as yf

    data, failed = {}, []
    for name, ticker in YAHOO_TICKERS.items():
        try:
            raw = yf.download(ticker, start=start, end=end, interval="1d", progress=False, auto_adjust=True)
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            s = raw["Close"].squeeze() if not raw.empty else None
            if isinstance(s, pd.Series) and len(s) > 0:
                data[name] = s
                log.info("Yahoo %s (%s): %d rows", name, ticker, len(s))
            else:
                failed.append(name)
        except Exception as e:  # noqa: BLE001
            log.error("Yahoo %s: %s", name, e)
            failed.append(name)
    if failed:
        raise CollectionError(f"Yahoo series failed: {failed}")
    df = pd.DataFrame(data)
    df.index = pd.to_datetime(df.index)
    return to_month_end(df)


def to_month_end(daily: pd.DataFrame) -> pd.DataFrame:
    """Last available daily value in each month, labelled with the month's first day."""
    return daily.resample("MS").last()


def gaps_after_start(df: pd.DataFrame) -> dict:
    """Number of empty months after each column's first observation."""
    return {c: int(df[c].loc[df[c].first_valid_index():].isna().sum()) for c in df.columns
            if df[c].first_valid_index() is not None}


def combine(frames, today=None, end=None):
    """Join sources, check every expected column is present, drop the unfinished month.

    `end` (exclusive) is applied to the joined frame, so a source that ignores it cannot
    leave extra rows (FRED-only months would otherwise get a forward-filled SP500 later)."""
    df = pd.concat(frames, axis=1).sort_index()
    df = df.loc[~df.index.duplicated(keep="first")]

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise CollectionError(f"Missing variables: {missing}")
    df = df[EXPECTED_COLUMNS]

    if end is not None:
        df = df.loc[df.index < pd.Timestamp(end)]

    current_month = pd.Timestamp(today or date.today()).to_period("M").start_time
    dropped = df.index[df.index >= current_month]
    if len(dropped):
        log.info("dropping unfinished month(s): %s", [d.strftime("%Y-%m") for d in dropped])
    return df.loc[df.index < current_month]


def save_snapshot(df, save_dir=None, today=None):
    save_dir = save_dir or (PROJECT_ROOT / "data" / "raw")
    os.makedirs(save_dir, exist_ok=True)
    stamp = pd.Timestamp(today or date.today()).strftime("%Y%m%d")
    csv_path = os.path.join(save_dir, f"raw_data_{stamp}.csv")
    info_path = os.path.join(save_dir, f"raw_data_{stamp}_info.txt")

    out = df.copy()
    out.index.name = "Date"
    out.to_csv(csv_path, encoding="utf-8-sig")

    rel = os.path.relpath(csv_path, PROJECT_ROOT)
    with open(info_path, "w", encoding="utf-8") as f:
        f.write("[Raw Data Save Summary]\n")
        f.write(f"shape: {out.shape[0]} rows x {out.shape[1]} columns\n")
        f.write(f"period: {out.index.min():%Y-%m} ~ {out.index.max():%Y-%m}\n")
        f.write(f"csv_path: {rel}\n\n")
        f.write("[Missing Values by Column]\n")
        f.write(out.isna().sum().sort_values(ascending=False).to_string())
        f.write("\n")
    log.info("saved %s", rel)
    return csv_path


def collect(start=START_DATE, end=None):
    """`end` (YYYY-MM-DD, exclusive for every source) lets you rebuild a snapshot that stops where
    v1 did, e.g. end="2026-06-01" for data up to 2026-05."""
    end = end or date.today().strftime("%Y-%m-%d")
    key = get_fred_api_key()
    df = combine([collect_fred(key, start, end), collect_yahoo(start, end)], end=end)
    gaps = {c: n for c, n in gaps_after_start(df[list(YAHOO_TICKERS)]).items() if n}
    if gaps:
        log.warning("Yahoo series still have empty months after their start: %s", gaps)
    log.info("collected %d months x %d variables (%s ~ %s)", *df.shape, f"{df.index[0]:%Y-%m}", f"{df.index[-1]:%Y-%m}")
    return save_snapshot(df)
