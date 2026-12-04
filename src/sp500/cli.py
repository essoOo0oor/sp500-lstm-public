"""Command-line entry point: `python -m sp500 <command>`."""
import argparse
import logging
import os
import sys
from dataclasses import replace

from .config import DEFAULT_SEEDS, PRESETS


def _common(p):
    p.add_argument("--preset", default="v1.1", choices=list(PRESETS),
                   help="settings preset (v1 = original, v1.1 = per-model seeds). Default: v1.1")
    p.add_argument("--out", default=None, help="result folder (default depends on the preset)")
    p.add_argument("--raw", default=None, help="raw data CSV (default: data/raw/raw_data.csv)")


def _resolve(args):
    cfg, default_out = PRESETS[args.preset]
    if args.raw:
        cfg = replace(cfg, raw_path=args.raw)
    out = args.out or default_out
    models = os.path.join("output", "models", os.path.basename(os.path.normpath(out)))
    return cfg, out, models


def main(argv=None):
    parser = argparse.ArgumentParser(prog="sp500", description="S&P 500 monthly forecasting experiments")
    parser.add_argument("-q", "--quiet", action="store_true", help="only print warnings")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="main comparison over several seeds")
    _common(p)
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)

    p = sub.add_parser("horizon", help="forecast horizons x seeds")
    _common(p)
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 3, 6, 12])
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)

    p = sub.add_parser("ablation", help="20 variables vs S&P 500 only, hidden 64 vs 32")
    _common(p)
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)

    p = sub.add_parser("lag", help="lag attention weights across seeds")
    _common(p)
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)

    p = sub.add_parser("lag-compare", help="lag attention under four settings (one seed)")
    _common(p)
    p.add_argument("--seed", type=int, default=42)

    p = sub.add_parser("diagnose", help="return-based diagnostics and baselines from saved predictions")
    p.add_argument("--out", default="output/results_v1.1", help="result folder with seed_* subfolders")
    p.add_argument("--raw", default=None, help="raw data CSV (default: the one recorded in each run)")
    p.add_argument("--models", default=None,
                   help="folder with seed_*/ checkpoints for attention diagnostics (default: as recorded)")

    p = sub.add_parser("plot", help="summary figures from an existing result folder")
    p.add_argument("--out", default="output/results_v1.1")

    p = sub.add_parser("collect", help="download a new dated data snapshot (needs FRED_API_KEY)")
    p.add_argument("--start", default="2000-01-01")
    p.add_argument("--end", default=None, help="YYYY-MM-DD, e.g. 2026-06-01 to stop at 2026-05 like v1")

    p = sub.add_parser("walk-forward",
                       help="1-month expanding-window walk-forward: HistMean, zero, AR(1), Ridge")
    p.add_argument("--raw", default="data/raw/raw_data.csv", help="raw data CSV")
    p.add_argument("--out", default="output/reproduced/walk-forward", help="output folder (default: %(default)s)")
    p.add_argument("--start", default="2012-01", help="first target month (YYYY-MM)")
    p.add_argument("--end", default="2021-04", help="last target month, inclusive (YYYY-MM)")
    p.add_argument("--refit-every", type=int, default=12, help="months between refits")
    p.add_argument("--ridge-alpha", type=float, default=None,
                   help="fix the Ridge penalty (default: chosen at each refit from earlier data)")

    p = sub.add_parser("walk-forward-lstm",
                       help="the same walk-forward with the Attention LSTM added (several seeds)")
    p.add_argument("--raw", default="data/raw/raw_data.csv", help="raw data CSV")
    p.add_argument("--out", default="output/reproduced/walk-forward-lstm", help="output folder (default: %(default)s)")
    p.add_argument("--start", default="2012-01", help="first target month (YYYY-MM)")
    p.add_argument("--end", default="2021-04", help="last target month, inclusive (YYYY-MM)")
    p.add_argument("--refit-every", type=int, default=12, help="months between refits")
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")

    if args.command == "walk-forward":
        from .experiments.walk_forward import RIDGE_ALPHAS, run_experiment
        alphas = RIDGE_ALPHAS if args.ridge_alpha is None else (args.ridge_alpha,)
        run_experiment(args.raw, args.out, args.start, args.end, args.refit_every, alphas)
        return 0

    if args.command == "walk-forward-lstm":
        from .experiments.walk_forward_lstm import run_experiment
        run_experiment(args.raw, args.out, args.seeds, args.start, args.end, args.refit_every)
        return 0

    if args.command == "collect":
        from .collect import collect
        collect(start=args.start, end=args.end)
        return 0

    if args.command == "diagnose":
        from .experiments.diagnose import run_diagnostics
        run_diagnostics(args.out, raw_path=args.raw, model_root=args.models)
        return 0

    if args.command == "plot":
        from . import plots
        for fn in (plots.plot_horizon_summary, plots.plot_lag_multiseed, plots.plot_pred_vs_actual):
            try:
                print("saved", fn(args.out))
            except FileNotFoundError as e:
                print(f"skipped {fn.__name__}: {e.filename} not found")
        return 0

    cfg, out, models = _resolve(args)
    if args.command == "train":
        from .experiments.multiseed import run_multiseed
        from .experiments.diagnose import run_diagnostics
        run_multiseed(cfg, args.seeds, out, models)
        run_diagnostics(out)
    elif args.command == "horizon":
        from .experiments.multiseed import run_horizons
        run_horizons(cfg, args.horizons, args.seeds, out, models)
    elif args.command == "ablation":
        from .experiments.ablation import run_ablation
        run_ablation(cfg, args.seeds, out, models)
    elif args.command == "lag":
        from .experiments.lag import run_lag_multiseed
        run_lag_multiseed(cfg, args.seeds, out, models)
    elif args.command == "lag-compare":
        from .experiments.lag import run_lag_compare
        run_lag_compare(replace(cfg, seed=args.seed), out, models)
    return 0


if __name__ == "__main__":
    sys.exit(main())
