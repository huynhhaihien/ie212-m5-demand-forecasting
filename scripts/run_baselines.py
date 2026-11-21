"""Explicit smoke/full runs. Full runs require successful smoke evidence."""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd

from evaluation.data import fingerprints, load_sales, load_calendar, load_prices, dollar_weights, folds
from evaluation.metrics import M5Evaluator
from models.baselines import seasonal_naive, ets_forecast


def run(args):
    if args.output_dir.exists():
        raise ValueError("Use a new output directory to preserve previous evidence")
    fingerprint = fingerprints(args.data_dir)
    if args.scope == "full":
        if args.smoke_evidence is None:
            raise ValueError("Full execution requires --smoke-evidence <successful smoke manifest.json>")
        smoke = json.loads(args.smoke_evidence.read_text(encoding="utf-8"))
        if (smoke.get("scope") != "smoke" or smoke.get("status") != "PASS"
                or smoke.get("inputs") != fingerprint
                or smoke.get("models") != args.models):
            raise ValueError("Smoke evidence must pass with identical data and models")
    started = time.perf_counter()
    metadata, sales, days = load_sales(args.data_dir, args.smoke_series if args.scope == "smoke" else None)
    calendar, dates = load_calendar(args.data_dir, days)
    prices = load_prices(args.data_dir)
    args.output_dir.mkdir(parents=True)
    manifest = {"started_utc": datetime.now(timezone.utc).isoformat(), "scope": args.scope,
                "series_count": len(metadata), "inputs": fingerprint, "models": args.models,
                "python": platform.python_version(), "status": "RUNNING",
                "versions": {p: importlib.metadata.version(p) for p in ["numpy", "pandas"]},
                "configuration": {"season": 7, "ets": "additive seasonal, no trend", "horizon": 28,
                                  "workers": args.workers},
                "windows": {}, "runs": []}
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    results = []
    try:
        for window, (end, forecast_dates) in folds(days, dates).items():
            weights = dollar_weights(metadata, sales[:, :end], days[:end], calendar, prices)
            evaluator = M5Evaluator(metadata, sales[:, :end], dates[:end], forecast_dates, weights)
            manifest["windows"][window] = {"training_end": str(dates[end - 1].date()),
                "forecast_start": str(forecast_dates[0].date()), "forecast_end": str(forecast_dates[-1].date())}
            for model in args.models:
                tick = time.perf_counter()
                target = args.output_dir / window / model
                target.mkdir(parents=True)
                if model == "seasonal_naive":
                    predicted = seasonal_naive(sales[:, :end])
                    failures = 0
                else:
                    predicted, diagnostic = ets_forecast(sales[:, :end], workers=args.workers,
                                                          progress_path=target / "progress.json")
                    diagnostic = pd.DataFrame(diagnostic)
                    diagnostic["series_id"] = metadata.series_id.to_numpy()
                    diagnostic.to_csv(target / "fits.csv", index=False)
                    failures = int((diagnostic.status != "ok").sum())
                np.save(target / "predictions.npy", predicted)
                metadata[["series_id"]].to_csv(target / "series_order.csv", index=False)
                run_record = {"model": model, "window": window, "failed_series": failures,
                              "seconds": time.perf_counter() - tick}
                manifest["runs"].append(run_record)
                if failures:
                    raise RuntimeError(f"ETS failed on {failures} series; scope/model unchanged; see fits.csv")
                metrics, per_series, levels = evaluator.evaluate(sales[:, end:end + 28], predicted)
                per_series.to_csv(target / "per_series.csv", index=False)
                levels.to_csv(target / "levels.csv", index=False)
                results.append({"model": model, **metrics, "window": window, "scope": args.scope,
                                "series_count": len(metadata), **run_record})
                pd.DataFrame(results).to_csv(args.output_dir / "baseline_results.csv", index=False)
                print(json.dumps(results[-1]), flush=True)
        if fingerprints(args.data_dir) != fingerprint:
            raise RuntimeError("Input fingerprints changed during execution")
        manifest["status"] = "PASS"
    except Exception as exc:
        manifest["status"] = "FAIL"
        manifest["error"] = str(exc)
        raise
    finally:
        manifest["seconds"] = time.perf_counter() - started
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/m5"))
    parser.add_argument("--scope", choices=["smoke", "full"], required=True)
    parser.add_argument("--smoke-series", type=int, default=4)
    parser.add_argument("--smoke-evidence", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--models", nargs="+", choices=["seasonal_naive", "ets"],
                        default=["seasonal_naive", "ets"])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.smoke_series <= 0 or args.workers <= 0:
        parser.error("--smoke-series and --workers must be positive")
    run(args)


if __name__ == "__main__":
    main()
