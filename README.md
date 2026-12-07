# S&P 500 Monthly Return Forecasting with LSTMs

I started this project to practice using LSTMs on economic time series. The task was to forecast the S&P 500’s next-month log return from monthly data.

The first runs made LagAware Attention LSTM look like the strongest model. The ranking changed after I gave each model its own random seed, so I revisited the results using return errors and a historical-mean baseline. This repository shares the experiment code and aggregate results from those runs.

I published this as a separate repository so readers can inspect the code and reported results while the original research snapshot stays private. I had not verified redistribution terms for every Yahoo Finance and FRED series in that snapshot, so the dashboard and demo use generated monthly data. The synthetic inputs let readers run the evaluation workflow. Reproducing the reported market-data scores requires the original inputs.
The synthetic data is generated without a predictive relationship between past inputs and future return fluctuations. Use the demo to run the evaluation workflow. Its scores describe the synthetic data only.

## What I found

### LSTM experiments · May 2021–May 2026

- **Model rankings were sensitive to initialization.** LagAware Attention LSTM led the original comparison by price RMSE. Attention LSTM led after switching to independent per-model seeds.
- **The historical mean was a strong baseline.** In the v1.1 runs, every model had negative average out-of-sample R² against the mean return estimated on the training period.
- **The LagAware attention weights changed little across months.** They closely matched the weights computed from the lag embeddings alone. The attention plot mainly shows which positions in the input window the model tended to favor.

I also removed backward filling in the v2 preprocessing settings, reduced the input set from 20 to 15 series, and tested transformations and fixed publication delays. The revised settings did not show a consistent improvement over the historical mean. I used this 61-month period to explore several settings, so the results are exploratory.

#### How the forecasts behaved

Several v1.1 models produced forecasts that barely changed from month to month. Their prediction standard deviations were around 0.002–0.004, compared with about 0.045 for actual monthly returns. After transforming the inputs in v2-3.3, forecasts varied more, but every model had a higher return RMSE than the historical mean in that run. These checks show how the forecasts behaved. The experiments leave open how much the small training sample and weak predictive signal each contributed.

### Simple baselines · January 2012–April 2021

This walk-forward experiment compares four simple forecasting rules over the same 112 months. It uses an expanding historical mean as the reference for out-of-sample R². The original LSTM experiments used a fixed historical mean from a single training split. The walk-forward uses an expanding mean and annual model refits. Compare scores within each setup. The 112 forecast months overlap the original experiment’s training and validation history, so they are a comparison window.

| Forecast | Return RMSE | Out-of-sample R² |
|---|---:|---:|
| Expanding historical mean | **0.03895** | **0.00%** |
| Ridge | 0.03910 | −0.73% |
| Zero return | 0.03939 | −2.26% |
| AR(1) | 0.03941 | −2.34% |

The expanding historical mean had the lowest return RMSE. It updates monthly as new returns become available. AR(1) and Ridge produce monthly forecasts and refit once a year using earlier data.

### Attention LSTM in the same walk-forward

The Attention LSTM was added to the same 112 months, with the same seven inputs and yearly refit dates, using five seeds and the repository's existing training settings.

Both models use the same seven monthly features built from six raw columns: S&P 500 1-month and 12-month log returns, NASDAQ 1-month log return, log VIX, DXY 1-month log return, the 10y–2y term spread, and the 1-month change in the 10-year yield. Rate features are lagged one extra month for publication delay. Ridge uses only the latest row (1 × 7), while the Attention LSTM reads the last 12 rows (12 × 7) as a sequence.

| Forecast | Return RMSE | Out-of-sample R² |
|---|---:|---:|
| Expanding historical mean | 0.03895 | 0.00% |
| Attention LSTM (mean ± std of 5 seeds) | 0.03903 ± 0.00020 | −0.38 ± 1.02% |

Individual seeds range from −1.94% to +0.64%, so the sign of R² depends on the seed. The row averages the per-seed scores; it is not an ensemble forecast.

- The LSTM reads 12 monthly feature rows, while Ridge reads only the latest one.
- Each refit trains on the older 85% of sequences (102 at the first refit) and early-stops on the latest 15% (18), which are not used for a final refit. AR(1) and Ridge use all earlier months.
- In 32 of 50 fits, the checkpoint with the lowest validation loss came from one of the first three epochs. The median best epoch was 2.
- The settings were not tuned for this run, but they were chosen in earlier work on a snapshot that includes these months. Treat the 112 months as a comparison window, not an untouched test.
- Seeds measure sensitivity to initialization, not uncertainty from the short evaluation period. No significance test was run.

## Run the demo

Use Python 3.10 or newer. From the repository root, create and activate a virtual environment, then run:

```bash
python -m pip install -e ".[dev]"
python examples/make_synthetic_data.py
python -m sp500 walk-forward --raw output/demo/synthetic_monthly.csv --out output/demo/baselines
python -m sp500 walk-forward-lstm --raw output/demo/synthetic_monthly.csv --out output/demo/lstm --seeds 42
```

Open `summary.csv` in either output folder to see the scores from the fictional inputs. The one-seed LSTM demo exercises the training path. The reported market-data experiment used five seeds.

### Dashboard

Live demo: https://sp500-lstm-public.streamlit.app/
From the repository root, install the dashboard requirements and start Streamlit: 

```bash
python -m pip install -r streamlit_app/requirements.txt
python -m streamlit run streamlit_app/app.py
```

Overview introduces the comparison with the historical mean and the two evaluation periods. Research traces the results from the original split to the walk-forward and shows synthetic predictions and residuals. Lag Interpretation uses illustrative weights to explain the follow-up attention check and reports the measured diagnostic separately. Data Pipeline describes input timing and previews fictional monthly data. Open **Reproduce the workflow** to run the four baseline rules on the same generated inputs and evaluation code used by the CLI demo.

## Run with your own data

Use data you have permission to process. Prepare a monthly CSV with `Date` as its first column and `SP500`, `NASDAQ`, `VIX`, `DXY`, `T10Y`, and `T2Y` as inputs. Label each month with its first calendar day and record the final observed values for that month. See [the input schema](docs/data-format.md) for units and training-history requirements.

```bash
python -m sp500 walk-forward --raw path/to/monthly.csv --out output/local-baselines
python -m sp500 walk-forward-lstm --raw path/to/monthly.csv --out output/local-comparison
```

The public edition shares aggregate scores and the evaluation procedure. Matching the reported market-data scores requires the original input values. A different data source or snapshot can produce different scores.

Run the included tests with:

```bash
python -m pytest -q
```

Both walk-forward commands write under `output/reproduced/` by default. Use a distinct `--out` for runs you want to keep. An end month of May 2021 or later triggers a warning and sets `includes_seen_months` in `run.json`, marking that the run extends beyond the comparison cutoff.

## Data and limitations

The private research snapshot covered January 2000 through May 2026 and combined market and economic series from Yahoo Finance and FRED. The forecast target is the log change in the S&P 500 index between consecutive month-end closes.

The snapshot includes revised FRED values. Fixed publication delays approximate availability and leave later revisions in the data. The walk-forward delays its Treasury yield inputs by an additional month.

The evaluation periods are short for judging small differences in monthly forecast errors. Repeating the LSTM runs across seeds shows how sensitive the results are to initialization. The experiment does not establish how the models would perform in other periods.

The walk-forward inputs are market series, so the comparison leaves open whether adding indicators such as inflation or unemployment would help. The small gap between Attention LSTM and Ridge in this window leaves their relative performance uncertain.

## License

The project code and documentation in this public edition are available under the [MIT License](LICENSE). Third-party libraries and source data from FRED and Yahoo Finance remain subject to their respective terms. The original market-data snapshot is held separately.
