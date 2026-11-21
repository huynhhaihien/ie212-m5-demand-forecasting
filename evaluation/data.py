"""Read-only raw M5 loaders and fold-specific historical revenue weights."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

FILES = ("sales_train_evaluation.csv", "calendar.csv", "sell_prices.csv")
META = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


def fingerprints(data_dir):
    records = []
    for name in FILES:
        path = Path(data_dir) / name
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        records.append({"file": name, "bytes": path.stat().st_size,
                        "sha256": digest.hexdigest()})
    return records


def load_sales(data_dir, limit=None):
    path = Path(data_dir) / FILES[0]
    columns = pd.read_csv(path, nrows=0).columns.tolist()
    days = [c for c in columns if c.startswith("d_")]
    if columns[:6] != META or days != [f"d_{i}" for i in range(1, len(days) + 1)]:
        raise ValueError("Unexpected sales schema or missing/unordered daily columns")
    if len(days) < 84:
        raise ValueError("Insufficient history for train/validation/test")
    # Parse chunks as float64 to validate before conversion, without rounding
    # large integer values as float32 would do.
    metadata, arrays = [], []
    remaining = limit
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    for chunk in pd.read_csv(path, dtype={d: "float64" for d in days}, chunksize=1000):
        if remaining is not None:
            chunk = chunk.iloc[:remaining]
            remaining -= len(chunk)
        values = chunk[days].to_numpy()
        if not np.isfinite(values).all() or np.any(values < 0) or np.any(values != np.floor(values)):
            raise ValueError("Sales must contain finite nonnegative integer observations")
        if np.any(values > np.iinfo(np.int32).max):
            raise ValueError("Sales exceed int32 range")
        metadata.append(chunk[META].rename(columns={"id": "series_id"}))
        arrays.append(values.astype("int32"))
        if remaining == 0:
            break
    meta = pd.concat(metadata, ignore_index=True)
    if meta.isna().any().any() or meta.series_id.duplicated().any() or meta.duplicated(["item_id", "store_id"]).any():
        raise ValueError("Missing or duplicate sales metadata keys")
    return meta, np.concatenate(arrays), days


def load_calendar(data_dir, days):
    calendar = pd.read_csv(Path(data_dir) / "calendar.csv", parse_dates=["date"])
    if calendar.d.duplicated().any() or calendar.date.duplicated().any():
        raise ValueError("Duplicate calendar keys")
    aligned = calendar.set_index("d").reindex(days)
    if aligned[["date", "wm_yr_wk"]].isna().any().any():
        raise ValueError("Sales day missing from calendar")
    if not np.all(np.diff(aligned.date.values) == np.timedelta64(1, "D")):
        raise ValueError("Calendar sales dates are not consecutive")
    return calendar, pd.DatetimeIndex(aligned.date)


def load_prices(data_dir):
    prices = pd.read_csv(Path(data_dir) / "sell_prices.csv",
                         dtype={"store_id": "category", "item_id": "category",
                                "wm_yr_wk": "int32", "sell_price": "float64"})
    if prices.duplicated(["store_id", "item_id", "wm_yr_wk"]).any():
        raise ValueError("Duplicate price keys; join would multiply observations")
    return prices


def folds(days, dates):
    return {"validation": (len(days) - 56, dates[-56:-28]),
            "test": (len(days) - 28, dates[-28:])}


def dollar_weights(metadata, history, training_days, calendar, prices):
    """Only the final 28 days *before* forecast are used; never future prices.

    Missing price is acceptable only for zero sales (zero revenue). Missing
    price with positive sales or invalid observed prices blocks scoring.
    """
    if history.shape[1] != len(training_days) or history.shape[1] < 28:
        raise ValueError("Weight history/days mismatch")
    weeks = calendar.set_index("d").loc[training_days[-28:], "wm_yr_wk"].to_numpy()
    relevant = prices[prices.wm_yr_wk.isin(weeks)].copy()
    if relevant.duplicated(["store_id", "item_id", "wm_yr_wk"]).any():
        raise ValueError("Duplicate historical price keys")
    lookup = relevant.set_index(["store_id", "item_id", "wm_yr_wk"])["sell_price"]
    weights = np.zeros(len(metadata), dtype=float)
    for week in np.unique(weeks):
        units = history[:, -28:][:, weeks == week].sum(axis=1, dtype=np.float64)
        keys = pd.MultiIndex.from_arrays([metadata.store_id, metadata.item_id,
                                         np.full(len(metadata), week)])
        price = lookup.reindex(keys).to_numpy(dtype=float)
        missing = np.isnan(price)
        if np.any(missing & (units > 0)):
            raise ValueError("Missing price for positive historical sales; cannot compute WRMSSE")
        if np.any((~missing) & ((~np.isfinite(price)) | (price <= 0))):
            raise ValueError("Historical prices must be finite and positive")
        # Zero-sales rows contribute zero, without filling the raw price table.
        valid = ~missing
        weights[valid] += units[valid] * price[valid]
    return weights
