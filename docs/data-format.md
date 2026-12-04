# Monthly input format

Use a CSV with `Date` as the first column. Label each month with its first calendar day (`YYYY-MM-01`) and use exactly one row per month.

## Walk-forward inputs

Use the final observed values for each month and provide contiguous, complete observations for the evaluation.

| Column | Value |
|---|---|
| `SP500` | Positive index level |
| `NASDAQ` | Positive NASDAQ Composite index level |
| `VIX` | Positive volatility index level |
| `DXY` | Positive U.S. Dollar Index level |
| `T10Y`, `T2Y` | Treasury yields in percentage points |

The walk-forward uses the previous month's market values and delays Treasury yield inputs by one additional month. Use data you are authorized to process and verify when the values were available.

For the reported comparison, the first and last target months were January 2012 and April 2021, inclusive. The models refit every 12 months, and the Attention LSTM seeds were 42, 1, 2, 3, and 4. The defaults require at least 120 complete LSTM training windows before the first target month.

```bash
python -m sp500 walk-forward-lstm --raw path/to/monthly.csv --out output/local-comparison
```

## Original single-split inputs

The reported v1 and v1.1 runs used `Date` plus these 20 input columns, in the original order:

```csv
Date,FedRate,Fed_Assets,T10Y,T2Y,CPI,M2,CaseShiller,TIPS_10Y,PPI,NASDAQ,Unemployment,Gold,WTI,DXY,SP500,VIX,OVX,GLD,GDX,Silver
```

The v2 preprocessing presets retain 15 inputs. They drop `OVX`, `GDX`, `GLD`, `TIPS_10Y`, and `Fed_Assets` because those series start later in the snapshot.

To rerun v1.1 with an authorized equivalent snapshot:

```bash
python -m sp500 train --preset v1.1 --raw path/to/monthly.csv --out output/local-v1.1
```
