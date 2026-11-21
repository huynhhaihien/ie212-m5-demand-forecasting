"""M5 RMSSE/WRMSSE; local holdout scores, not leaderboard submissions.

Reference: Mcompetitions/M5-methods, M5-Competitors-Guide.pdf, evaluation
section; Makridakis et al., doi:10.1016/j.ijforecast.2021.11.013.
Scales discard leading zeros, then average squared *one-step* differences.
Dollar-sales weights use the last 28 training days, normalized per level.
No epsilon, imputation, or silent dropping of degenerate series is allowed.
"""

import numpy as np
import pandas as pd

LEVELS = (
    (), ("state_id",), ("store_id",), ("cat_id",), ("dept_id",),
    ("state_id", "cat_id"), ("state_id", "dept_id"),
    ("store_id", "cat_id"), ("store_id", "dept_id"),
    ("item_id",), ("state_id", "item_id"), ("store_id", "item_id"),
)


def point_metrics(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("Actual/prediction shapes must match and be nonempty")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual and predictions must be finite")
    error = actual - predicted
    return {"rmse": float(np.sqrt(np.mean(error ** 2))),
            "mae": float(np.mean(np.abs(error)))}


def training_scales(history):
    history = np.asarray(history, dtype=float)
    scales = np.empty(len(history))
    for i, row in enumerate(history):
        active = np.flatnonzero(row != 0)
        start = int(active[0]) if len(active) else len(row)
        if len(row) - start < 2:
            raise ValueError(f"Undefined M5 scale: row {i} has fewer than two active observations")
        scales[i] = np.mean(np.diff(row[start:]) ** 2)
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("Undefined M5 scale: constant active history; no epsilon/drop fallback")
    return scales


class M5Evaluator:
    """Freeze metric context from training history only; reuse for any model.

    Metadata columns: series_id, item_id, dept_id, cat_id, store_id, state_id.
    Matrices use metadata row order and forecast_dates column order.
    dollars is a bottom-level vector of sales*price sums over the final 28
    training dates. Use data.dollar_weights to construct it without leakage.
    """

    def __init__(self, metadata, history, training_dates, forecast_dates, dollars):
        required = {"series_id", "item_id", "dept_id", "cat_id", "store_id", "state_id"}
        if not required.issubset(metadata.columns):
            raise ValueError(f"Missing metadata columns: {required - set(metadata.columns)}")
        self.metadata = metadata.reset_index(drop=True).copy()
        history = np.asarray(history)
        train = pd.DatetimeIndex(training_dates)
        self.dates = pd.DatetimeIndex(forecast_dates)
        if history.ndim != 2 or history.shape != (len(metadata), len(train)):
            raise ValueError("History dimensions do not match metadata/training dates")
        if len(train) < 28 or len(self.dates) != 28:
            raise ValueError("M5 requires >=28 training days and a 28-day horizon")
        for dates in (train, self.dates):
            if dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing:
                raise ValueError("Dates must be unique, ordered and valid")
            if not np.all(np.diff(dates.values) == np.timedelta64(1, "D")):
                raise ValueError("Dates must be consecutive daily observations")
        if train[-1] + pd.Timedelta(days=1) != self.dates[0]:
            raise ValueError("Forecast must begin immediately after training; no leakage")
        if self.metadata.isna().any().any() or self.metadata.series_id.duplicated().any():
            raise ValueError("Metadata must be nonmissing with unique series IDs")
        if self.metadata.duplicated(["store_id", "item_id"]).any():
            raise ValueError("Duplicate bottom-level store/item key")
        if not np.isfinite(history).all() or np.any(history < 0):
            raise ValueError("Training sales must be finite and nonnegative")
        dollars = np.asarray(dollars, dtype=float)
        if dollars.shape != (len(metadata),) or not np.isfinite(dollars).all() or np.any(dollars < 0):
            raise ValueError("Invalid historical dollar weights")
        if dollars.sum() <= 0:
            raise ValueError("Dollar weights must have a positive total")
        self.context = []
        for keys in LEVELS:
            if not keys:
                codes = np.zeros(len(metadata), dtype=int)
            else:
                index = pd.MultiIndex.from_frame(self.metadata[list(keys)])
                codes = pd.factorize(index, sort=True)[0]
            aggregate = self._aggregate(history, codes)
            scales = training_scales(aggregate)
            weight = np.bincount(codes, weights=dollars)
            self.context.append((codes, scales, weight / weight.sum() / len(LEVELS)))

    @staticmethod
    def _aggregate(values, codes):
        result = np.zeros((int(codes.max()) + 1, values.shape[1]), dtype=float)
        np.add.at(result, codes, values)
        return result

    def evaluate(self, actual, predicted):
        actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
        expected = (len(self.metadata), len(self.dates))
        if actual.shape != expected or predicted.shape != expected:
            raise ValueError(f"Expected actual/prediction matrix shape {expected}")
        result = point_metrics(actual, predicted)
        per_series_mse = np.mean((actual - predicted) ** 2, axis=1)
        bottom_scales = self.context[-1][1][self.context[-1][0]]
        per_series = self.metadata[["series_id"]].copy()
        per_series["rmse"] = np.sqrt(per_series_mse)
        per_series["mae"] = np.mean(np.abs(actual - predicted), axis=1)
        per_series["rmsse"] = np.sqrt(per_series_mse / bottom_scales)
        result["rmsse"] = float(per_series.rmsse.mean())
        levels = []
        for number, (codes, scales, weights) in enumerate(self.context, start=1):
            error = self._aggregate(actual - predicted, codes)
            rmsse = np.sqrt(np.mean(error ** 2, axis=1) / scales)
            contribution = float(np.dot(weights, rmsse))
            levels.append({"level": number, "series_count": len(scales),
                           "wrmsse_contribution": contribution})
        result["wrmsse"] = float(sum(x["wrmsse_contribution"] for x in levels))
        return result, per_series, pd.DataFrame(levels)

    def evaluate_frames(self, actual, predicted):
        """Strict long-table API, independent of row order and model type."""
        def matrix(frame, value):
            frame = frame.copy()
            if not {"series_id", "date", value}.issubset(frame.columns):
                raise ValueError(f"Expected series_id,date,{value}")
            frame["date"] = pd.to_datetime(frame["date"], errors="raise")
            if frame[["series_id", "date"]].isna().any().any():
                raise ValueError("Missing prediction/actual keys")
            if frame.duplicated(["series_id", "date"]).any():
                raise ValueError("Duplicate series/date keys")
            expected = pd.MultiIndex.from_product(
                [self.metadata.series_id, self.dates], names=["series_id", "date"])
            values = frame.set_index(["series_id", "date"])[value]
            if len(values) != len(expected) or len(expected.difference(values.index)):
                raise ValueError("Missing or extra series/date keys")
            return values.reindex(expected).to_numpy(dtype=float).reshape(len(self.metadata), -1)
        return self.evaluate(matrix(actual, "y_true"), matrix(predicted, "y_pred"))
