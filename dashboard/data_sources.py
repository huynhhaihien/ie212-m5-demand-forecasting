"""Read-only loaders for the accepted M5 experiment formats."""

import csv
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq


class DataError(ValueError):
    """An input exists but cannot be used safely."""


@dataclass(frozen=True)
class BaselineRun:
    models: tuple[str, ...]
    dates: dict[str, pd.DatetimeIndex]
    series_count: int


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8-sig") as source:
        data = json.load(source)
    if not isinstance(data, dict):
        raise DataError(f"{path.name}: cần một JSON object.")
    return data


def read_baseline_run(directory: Path) -> BaselineRun:
    manifest = read_json(directory / "manifest.json")
    if manifest.get("status") != "PASS" or manifest.get("scope") != "full":
        raise DataError("Manifest phải thuộc lượt Full Baseline đã PASS.")
    try:
        models = tuple(manifest["models"])
        series_count = manifest["series_count"]
        horizon = manifest["configuration"]["horizon"]
        if (not models or len(set(models)) != len(models)
                or not all(isinstance(model, str) and model.isidentifier() for model in models)
                or type(horizon) is not int or horizon <= 0
                or type(series_count) is not int or series_count <= 0):
            raise ValueError
        dates = {}
        for fold in ("validation", "test"):
            window = manifest["windows"][fold]
            start = date.fromisoformat(window["forecast_start"])
            end = date.fromisoformat(window["forecast_end"])
            train_end = date.fromisoformat(window["training_end"])
            if (end - start).days + 1 != horizon or (start - train_end).days != 1:
                raise ValueError
            dates[fold] = pd.date_range(start, end, freq="D")
    except (KeyError, TypeError, ValueError) as error:
        raise DataError("Manifest có model, số chuỗi hoặc cửa sổ đánh giá không hợp lệ.") from error
    return BaselineRun(models, dates, series_count)


def read_series_order(directory: Path, expected_count: int) -> pd.DataFrame:
    order = pd.read_csv(directory / "series_order.csv", usecols=["series_id"], dtype="string")
    ids = order["series_id"]
    fields = ids.str.extract(r"^(?P<item_id>.+)_(?P<store_id>[A-Z]{2}_\d+)_(?:evaluation|validation)$")
    if len(ids) != expected_count or not ids.is_unique or fields.isna().any().any():
        raise DataError("series_order.csv có ID sai, trùng hoặc không đủ số chuỗi.")
    # The original row index is the row offset in predictions.npy.
    return order.join(fields)


def read_forecast(directory: Path, series_count: int, dates: pd.DatetimeIndex, row: int) -> np.ndarray:
    predictions = np.load(directory / "predictions.npy", mmap_mode="r", allow_pickle=False)
    if (not isinstance(predictions, np.ndarray) or predictions.shape != (series_count, len(dates))
            or predictions.dtype != np.dtype("float64") or not 0 <= row < series_count):
        raise DataError("Ma trận dự báo không khớp thứ tự ID hoặc số ngày trong manifest.")
    values = np.array(predictions[row], copy=True)
    if not np.isfinite(values).all():
        raise DataError("Dự báo chứa giá trị không hữu hạn.")
    return values


def read_actuals(parquet_dir: Path, store: str, series_id: str, dates: pd.DatetimeIndex) -> pd.Series:
    if not parquet_dir.is_dir():
        raise FileNotFoundError(f"Chưa có thư mục Batch ETL Parquet: {parquet_dir.name}")
    dataset = ds.dataset(parquet_dir, format="parquet", partitioning="hive")
    needed = {"id", "store_id", "date", "sales"}
    if not needed.issubset(dataset.schema.names):
        raise DataError("Parquet ETL thiếu một trong các cột id, store_id, date, sales.")
    date_type = dataset.schema.field("date").type
    if not pa.types.is_date(date_type):
        raise DataError("Cột date của Batch ETL phải là ngày Arrow.")
    selected = (
        (ds.field("store_id") == store)
        & (ds.field("id") == series_id)
        & (ds.field("date") >= dates[0].date())
        & (ds.field("date") <= dates[-1].date())
    )
    table = dataset.to_table(
        columns=["date", "sales"], filter=selected,
        batch_size=8192, batch_readahead=1, fragment_readahead=1,
    ).to_pandas()
    day = pd.to_datetime(table["date"])
    sales = pd.to_numeric(table["sales"])
    if day.duplicated().any() or not np.isfinite(sales.dropna()).all() or (sales.dropna() < 0).any():
        raise DataError("Actual có khóa ID/ngày trùng hoặc số lượng không hợp lệ.")
    return pd.Series(sales.to_numpy(), index=day, name="actual").reindex(dates)


def forecast_frame(dates: pd.DatetimeIndex, actual: pd.Series, forecast: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"actual": actual.reindex(dates), "forecast": forecast}, index=dates)
    frame["absolute_error"] = (frame["actual"] - frame["forecast"]).abs()
    frame["rolling_mae"] = frame["absolute_error"].rolling(window=7, min_periods=7).mean()
    return frame.rename_axis("date").reset_index()


STREAM_PHASE = {"v1": "test", "v2": "forecast"}
BENCHMARK_NUMERIC = [
    "batch_id", "rows_in", "rows_scored", "elapsed_s", "throughput_rows_per_s",
    "latency_p50_ms", "latency_p95_ms", "latency_max_ms",
]
V2_COLUMNS = {"model", "rows_skipped_no_history"}
STREAM_KEYS = ["id", "store_id", "item_id"]


def benchmark_version(columns) -> str:
    present = V2_COLUMNS.intersection(columns)
    if present and present != V2_COLUMNS:
        raise DataError("CSV v2 phải có cả model và rows_skipped_no_history.")
    return "v2" if present else "v1"


def stream_csv_version(path: Path) -> str:
    with path.open(encoding="utf-8-sig", newline="") as source:
        return benchmark_version(next(csv.reader(source), []))


def read_stream_benchmark(path: Path, expected_version: str | None = None) -> pd.DataFrame:
    # The producer appends newline-terminated records. Ignore the unfinished tail.
    raw = path.read_bytes()
    if not raw.endswith(b"\n"):
        raw = raw.rpartition(b"\n")[0]
    try:
        records = [row for row in csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True) if row]
    except (csv.Error, UnicodeError) as error:
        raise DataError("Không đọc được định dạng CSV benchmark.") from error
    if not records:
        raise DataError("CSV benchmark chưa có dòng hoàn chỉnh.")
    header, *rows = records
    version = benchmark_version(header)
    if expected_version is not None and version != expected_version:
        raise DataError(f"CSV có schema {version}, khác nguồn {expected_version} đã chọn.")
    required = {"phase", "ts_utc", *BENCHMARK_NUMERIC}
    if not required.issubset(header) or len(set(header)) != len(header):
        raise DataError("CSV benchmark thiếu cột bắt buộc hoặc header bị trùng.")
    if not rows or any(len(row) != len(header) for row in rows):
        raise DataError("CSV benchmark thiếu batch hoặc có dòng sai số cột.")
    batches = pd.DataFrame(rows, columns=header)
    batches["ts_utc"] = pd.to_datetime(batches["ts_utc"], utc=True, format="ISO8601")
    counters = ["batch_id", "rows_in", "rows_scored"]
    numeric = list(BENCHMARK_NUMERIC)
    if version == "v2":
        counters.append("rows_skipped_no_history")
        numeric.append("rows_skipped_no_history")
        if batches["model"].str.strip().eq("").any() or batches["model"].nunique() != 1:
            raise DataError("CSV v2 phải thuộc một model của một lượt chạy.")
    else:
        batches["model"] = "LightGBM v1"
    batches[numeric] = batches[numeric].replace("", np.nan).apply(pd.to_numeric)
    base = batches[[*counters, "elapsed_s", "throughput_rows_per_s"]]
    forecast_phase = STREAM_PHASE[version]
    has_forecast = batches["phase"].eq(forecast_phase)
    if (not np.isfinite(base).all().all() or (base < 0).any().any()
            or (batches[counters] % 1 != 0).any().any() or batches["ts_utc"].isna().any()
            or (batches["elapsed_s"] <= 0).any() or batches["batch_id"].duplicated().any()
            or not batches["batch_id"].is_monotonic_increasing
            or not batches["phase"].isin(["warmup", forecast_phase]).all()
            or ((batches["rows_scored"] > 0) != has_forecast).any()
            or (batches["rows_scored"] > batches["rows_in"]).any()):
        raise DataError("CSV benchmark có batch trùng, phase sai hoặc số đếm không hợp lệ.")
    if version == "v2" and (
        batches["rows_scored"] + batches["rows_skipped_no_history"] > batches["rows_in"]
    ).any():
        raise DataError("Tổng số dòng forecast và dòng thiếu lịch sử vượt rows_in.")
    batches[counters] = batches[counters].astype("int64")
    latency_columns = BENCHMARK_NUMERIC[5:]
    latency = batches.loc[has_forecast, latency_columns]
    if (not np.isfinite(latency).all().all() or (latency < 0).any().any()
            or (latency["latency_p50_ms"] > latency["latency_p95_ms"]).any()
            or (latency["latency_p95_ms"] > latency["latency_max_ms"]).any()
            or batches.loc[~has_forecast, latency_columns].notna().any().any()):
        raise DataError("Latency phải có giá trị hợp lệ ở batch có dự báo và trống ở warmup.")
    return batches.assign(version=version, has_forecast=has_forecast).sort_values(
        ["ts_utc", "batch_id"]
    ).reset_index(drop=True)


def stream_forecast_columns(version: str) -> list[str]:
    return [*STREAM_KEYS, "date", "y_pred", "latency_ms", "target_date" if version == "v2" else "sales"]


def file_signature(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


@lru_cache(maxsize=512)
def valid_stream_batch(path, signature, version, batch_id, rows_scored, latency) -> bool:
    # The file signature invalidates validation when a partial file grows or is replaced.
    with pq.ParquetFile(path) as parquet:
        if parquet.metadata.num_rows != rows_scored:
            return False
        schema = parquet.schema_arrow
        required = stream_forecast_columns(version)
        if not set(required).issubset(schema.names) or (version == "v1" and "target_date" in schema.names):
            return False
        date_columns = ["date", "target_date"] if version == "v2" else ["date"]
        for name in date_columns:
            kind = schema.field(name).type
            if not (pa.types.is_string(kind) or pa.types.is_large_string(kind)
                    or pa.types.is_date(kind) or pa.types.is_timestamp(kind)):
                return False
        numeric = ["y_pred", "latency_ms"] + (["sales"] if version == "v1" else [])
        if not all(pa.types.is_integer(schema.field(name).type) or pa.types.is_floating(schema.field(name).type)
                   for name in numeric):
            return False
        if "batch_id" in schema.names:
            ids = parquet.read(columns=["batch_id"])["batch_id"]
            if ids.null_count or {item.as_py() for item in ids.unique()} != {batch_id}:
                return False
        if latency is not None:
            samples = parquet.read(columns=["latency_ms"])["latency_ms"].to_numpy()
            if not np.isfinite(samples).all() or (samples < 0).any():
                return False
            actual = tuple(round(float(sample), 1) for sample in np.percentile(samples, [50, 95, 100]))
            if actual != latency:
                return False
    return file_signature(path) == signature


def completed_stream_batches(directory: Path | None, batches: pd.DataFrame, *, live: bool = False) -> dict[int, Path]:
    """Pair finished CSV records and Parquet within the configured run."""
    result = {}
    if directory is None:
        return result
    version = batches["version"].iat[0]
    for row in batches.loc[batches["has_forecast"]].itertuples():
        path = directory / f"batch_{row.batch_id}.parquet"
        latency = (row.latency_p50_ms, row.latency_p95_ms, row.latency_max_ms) if live else None
        try:
            if valid_stream_batch(path, file_signature(path), version, row.batch_id, row.rows_scored, latency):
                result[row.batch_id] = path
        except (OSError, pa.ArrowException):
            continue
    return result


def read_observed_through(path: Path) -> date:
    value = path.read_text(encoding="utf-8-sig").strip()
    try:
        observed = date.fromisoformat(value)
        if observed.isoformat() == value:
            return observed
    except ValueError:
        pass
    raise DataError("Mốc actual phải là một dòng YYYY-MM-DD.")


def stream_catalog(ready: dict[int, Path]) -> pd.DataFrame:
    catalog = ds.dataset(list(ready.values()), format="parquet").to_table(columns=STREAM_KEYS).to_pandas()
    if catalog[STREAM_KEYS].isna().any().any():
        raise DataError("Forecast Parquet có ID hoặc cửa hàng trống.")
    return catalog.drop_duplicates().sort_values(["store_id", "item_id", "id"])


def normalize_stream_forecasts(rows: pd.DataFrame, version: str) -> pd.DataFrame:
    """Preserve the event date and key forecasts by their target date."""
    rows = rows.rename(columns={"date": "event_date"}).copy()
    rows["event_date"] = pd.to_datetime(rows["event_date"], format="ISO8601")
    rows["target_date"] = (
        pd.to_datetime(rows["target_date"], format="ISO8601") if version == "v2" else rows["event_date"]
    )
    horizon = 28 if version == "v2" else 0
    target = rows["target_date"]
    event = rows["event_date"]
    expected_id = rows["item_id"].astype("string") + "_" + rows["store_id"].astype("string")
    ids = rows["id"].astype("string")
    if (
        rows[STREAM_KEYS].isna().any().any()
        or not (ids.eq(expected_id + "_evaluation") | ids.eq(expected_id + "_validation")).all()
        or target.isna().any() or event.isna().any()
        or not (target.eq(target.dt.normalize()) & event.eq(event.dt.normalize())).all()
        or not (target - event).eq(pd.Timedelta(days=horizon)).all()
        or rows.duplicated(["store_id", "id", "target_date"]).any()
    ):
        raise DataError("Forecast có ID/cửa hàng sai, ngày đích không hợp lệ hoặc khóa bị trùng.")
    rows["y_pred"] = pd.to_numeric(rows["y_pred"])
    if not np.isfinite(rows["y_pred"]).all():
        raise DataError("Forecast Streaming có giá trị không hữu hạn.")
    return rows.sort_values("target_date")


def read_stream_forecast_csv(path: Path, batches: pd.DataFrame) -> pd.DataFrame:
    """Validate a saved v2 forecast export against its benchmark."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        header = next(csv.reader(source), [])
    required = set(stream_forecast_columns("v2"))
    if not required.issubset(header) or len(set(header)) != len(header):
        raise DataError("CSV dự báo thiếu cột v2 bắt buộc hoặc header bị trùng.")

    rows = pd.read_csv(path, encoding="utf-8-sig", dtype={key: "string" for key in STREAM_KEYS},
                       float_precision="round_trip")
    if rows.empty or not isinstance(rows.index, pd.RangeIndex):
        raise DataError("CSV dự báo trống hoặc có dòng sai số cột.")
    rows = normalize_stream_forecasts(rows, "v2")
    numeric = ["latency_ms"] + (["y_true"] if "y_true" in rows else [])
    rows[numeric] = rows[numeric].apply(pd.to_numeric)
    if not np.isfinite(rows[numeric]).all().all() or (rows[numeric] < 0).any().any():
        raise DataError("CSV dự báo có latency_ms hoặc y_true không hợp lệ.")

    expected = batches.loc[batches["has_forecast"]].set_index("batch_id")
    if expected.empty or not expected["version"].eq("v2").all() or len(rows) != expected["rows_scored"].sum():
        raise DataError("Số dòng CSV dự báo không khớp tổng rows_scored của benchmark v2.")
    if round(float(rows["latency_ms"].max()), 1) != expected["latency_max_ms"].max():
        raise DataError("Latency lớn nhất của CSV dự báo không khớp benchmark v2.")

    if "batch_id" in rows:
        ids = pd.to_numeric(rows["batch_id"])
        if not np.isfinite(ids).all() or not ids.isin(expected.index).all():
            raise DataError("CSV dự báo có batch_id không thuộc các batch forecast của benchmark.")
        grouped = rows.assign(batch_id=ids).groupby("batch_id")["latency_ms"]
        if not grouped.size().reindex(expected.index).eq(expected["rows_scored"]).all():
            raise DataError("Số dòng dự báo theo batch_id không khớp benchmark.")
        for percentile, column in [(0.5, "latency_p50_ms"), (0.95, "latency_p95_ms"), (1, "latency_max_ms")]:
            rounded = grouped.quantile(percentile).map(lambda value: round(float(value), 1))
            if not rounded.reindex(expected.index).eq(expected[column]).all():
                raise DataError("Latency theo batch_id không khớp benchmark.")

    return rows.rename(columns={"event_date": "date"})


def replay_store_summary(rows: pd.DataFrame, store: str) -> tuple[pd.DataFrame, float, float]:
    """Summarize one store from the validated per-product Replay CSV."""
    selected = rows.loc[rows["store_id"].eq(store)]
    if selected.empty or "y_true" not in selected:
        raise DataError("Cần dữ liệu dự báo và y_true của cửa hàng để tổng hợp Replay.")
    daily = (
        selected.assign(squared_error=(selected["y_pred"] - selected["y_true"]).pow(2))
        .groupby("target_date", as_index=False)
        .agg(y_pred=("y_pred", "sum"), y_true=("y_true", "sum"),
             mse=("squared_error", "mean"), series_count=("id", "size"))
    )
    daily["rmse"] = np.sqrt(daily.pop("mse"))
    p50, p95 = selected["latency_ms"].quantile([0.5, 0.95], interpolation="linear")
    return daily, float(p50), float(p95)


def stream_forecast_frame(
    rows: pd.DataFrame, version: str, parquet_dir: Path, *, replay: bool = True,
    observed_through: date | None = None,
) -> pd.DataFrame:
    selected = normalize_stream_forecasts(rows, version).set_index("target_date")
    if selected.empty or len(selected[STREAM_KEYS].drop_duplicates()) != 1:
        raise DataError("Cần chọn đúng một chuỗi Streaming có dự báo.")
    dates = pd.date_range(selected.index.min(), selected.index.max(), freq="D")
    # Live actuals need an observed-data cutoff; an ETL snapshot alone cannot supply one.
    available = dates if replay else (
        dates[:0] if observed_through is None else dates[dates <= pd.Timestamp(observed_through)]
    )
    if version == "v1":
        actual = pd.to_numeric(selected["sales"]).reindex(available)
    elif replay and "y_true" in selected:
        actual = pd.to_numeric(selected["y_true"]).reindex(available)
    elif len(available) and parquet_dir.is_dir():
        first = selected.iloc[0]
        actual = read_actuals(parquet_dir, first["store_id"], first["id"], available)
    else:
        actual = pd.Series(dtype="float64", index=available)
    if not np.isfinite(actual.dropna()).all() or (actual.dropna() < 0).any():
        raise DataError("Actual Streaming có số lượng không hợp lệ.")
    frame = forecast_frame(dates, actual, selected["y_pred"].reindex(dates).to_numpy())
    return frame.assign(event_date=selected["event_date"].reindex(dates).to_numpy())


def read_stream_rows(ready: dict[int, Path], version: str, store: str, series_id: str) -> pd.DataFrame:
    dataset = ds.dataset(list(ready.values()), format="parquet")
    selected = (ds.field("store_id") == store) & (ds.field("id") == series_id)
    return dataset.to_table(columns=stream_forecast_columns(version), filter=selected).to_pandas()


def read_stream_series(
    ready: dict[int, Path], version: str, parquet_dir: Path, store: str, series_id: str,
) -> pd.DataFrame:
    rows = read_stream_rows(ready, version, store, series_id)
    return stream_forecast_frame(rows, version, parquet_dir)
