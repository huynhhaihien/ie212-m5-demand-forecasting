"""CLI for predictions from any model; the shared M5 evaluator is the only scorer."""

import argparse
import json
from pathlib import Path

import pandas as pd

from evaluation.data import load_sales, load_calendar, load_prices, dollar_weights, folds
from evaluation.metrics import M5Evaluator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/m5"))
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--window", choices=["validation", "test"], default="test")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Use a new output directory; previous evidence is never overwritten")
    metadata, sales, days = load_sales(args.data_dir)
    calendar, dates = load_calendar(args.data_dir, days)
    end, forecast_dates = folds(days, dates)[args.window]
    prices = load_prices(args.data_dir)
    weights = dollar_weights(metadata, sales[:, :end], days[:end], calendar, prices)
    evaluator = M5Evaluator(metadata, sales[:, :end], dates[:end], forecast_dates, weights)
    actual = pd.DataFrame({"series_id": metadata.series_id.repeat(28).to_numpy(),
                           "date": list(forecast_dates) * len(metadata),
                           "y_true": sales[:, end:end + 28].ravel()})
    scores, series, levels = evaluator.evaluate_frames(actual, pd.read_csv(args.predictions))
    args.output_dir.mkdir(parents=True)
    series.to_csv(args.output_dir / "per_series.csv", index=False)
    levels.to_csv(args.output_dir / "levels.csv", index=False)
    (args.output_dir / "metrics.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
