"""Replay acceptance tests on artifact paths supplied by the operator."""

import csv
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.data_sources import (
    DataError, completed_stream_batches, forecast_frame, read_actuals,
    read_baseline_run, read_forecast, read_series_order, read_stream_benchmark,
)


@pytest.fixture
def paths():
    names = ("BASELINE", "ACTUAL", "BENCHMARK", "DATA")
    env = {name: os.getenv(f"M5_DASH_TEST_{name}") for name in names}
    if not all(env.values()):
        pytest.skip("Set M5_DASH_TEST_BASELINE, ACTUAL, BENCHMARK and DATA to the real artifacts.")
    return {name: Path(value) for name, value in env.items()}


@pytest.mark.parametrize("fold", ["validation", "test"])
@pytest.mark.parametrize("model", ["seasonal_naive", "ets"])
def test_forecast_and_actuals_match_sources(paths, fold, model):
    run = read_baseline_run(paths["BASELINE"])
    dates = run.dates[fold]
    assert len(dates) == 28
    directory = paths["BASELINE"] / fold / model
    order = read_series_order(directory, run.series_count)
    series_id = order.at[0, "series_id"]
    store = order.at[0, "store_id"]
    actual = read_actuals(paths["ACTUAL"], store, series_id, dates)
    calendar = pd.read_csv(paths["DATA"] / "calendar.csv", usecols=["date", "d"], index_col="date")
    raw_days = calendar.loc[dates.strftime("%Y-%m-%d"), "d"]
    with (paths["DATA"] / "sales_train_evaluation.csv").open(newline="", encoding="utf-8-sig") as source:
        sales = next(row for row in csv.DictReader(source) if row["id"] == series_id)
    np.testing.assert_array_equal(actual, [int(sales[d]) for d in raw_days])

    forecast = read_forecast(directory, run.series_count, dates, 0)
    matrix = np.load(directory / "predictions.npy", mmap_mode="r", allow_pickle=False)
    np.testing.assert_array_equal(forecast, matrix[0])
    frame = forecast_frame(dates, actual, forecast)
    assert frame["date"].tolist() == dates.tolist()
    expected = np.convolve(np.abs(actual.to_numpy() - forecast), np.ones(7) / 7, mode="valid")
    assert frame["rolling_mae"].iloc[:6].isna().all()
    np.testing.assert_allclose(frame["rolling_mae"].iloc[6:], expected, atol=1e-12)


def test_negative_ets_and_gap_remain_visible(paths):
    run = read_baseline_run(paths["BASELINE"])
    dates = run.dates["test"]
    directory = paths["BASELINE"] / "test/ets"
    matrix = np.load(directory / "predictions.npy", mmap_mode="r", allow_pickle=False)
    row, day = np.argwhere(matrix < 0)[0]
    prediction = read_forecast(directory, run.series_count, dates, int(row))
    assert prediction[day] == matrix[row, day] < 0
    order = read_series_order(directory, run.series_count)
    actual = read_actuals(paths["ACTUAL"], order.at[row, "store_id"], order.at[row, "series_id"], dates)
    actual.iloc[9] = np.nan
    frame = forecast_frame(dates, actual, prediction)
    assert frame["rolling_mae"].iloc[9:16].isna().all()
    assert pd.notna(frame.at[16, "rolling_mae"])


def test_stream_metrics_match_csv_and_missing_forecast(paths, tmp_path):
    batches = read_stream_benchmark(paths["BENCHMARK"])
    with paths["BENCHMARK"].open(newline="", encoding="utf-8-sig") as source:
        expected = {int(row["batch_id"]): row for row in csv.DictReader(source)}
    for batch in batches.itertuples():
        row = expected[batch.batch_id]
        assert batch.throughput_rows_per_s == float(row["throughput_rows_per_s"])
        for key in ("latency_p50_ms", "latency_p95_ms"):
            if row[key]:
                assert getattr(batch, key) == float(row[key])
            else:
                assert pd.isna(getattr(batch, key))
    first = batches.loc[batches["rows_scored"] > 0].iloc[0]
    (tmp_path / f"batch_{first.batch_id}.parquet").write_bytes(b"incomplete")
    assert completed_stream_batches(tmp_path, batches) == {}


def test_missing_and_invalid_inputs(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_baseline_run(tmp_path)
    (tmp_path / "manifest.json").write_text('{"scope":"smoke","status":"PASS"}', encoding="utf-8")
    with pytest.raises(DataError, match="Full Baseline"):
        read_baseline_run(tmp_path)
    invalid = tmp_path / "invalid.csv"
    invalid.write_text("unrecognized_column\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_stream_benchmark(invalid)


def test_filters_and_streaming_view(paths, tmp_path, monkeypatch):
    app = Path(__file__).resolve().parents[1] / "app.py"
    monkeypatch.syspath_prepend(str(app.parent))
    monkeypatch.setattr(sys, "argv", [
        str(app), "--baseline", str(paths["BASELINE"]), "--actual", str(paths["ACTUAL"]),
        "--streaming-benchmark", str(paths["BENCHMARK"]), "--streaming-forecasts", str(tmp_path),
    ])
    ui = AppTest.from_file(app).run(timeout=30)
    assert not ui.exception and ui.metric[0].value == "28/28"
    ui.selectbox[0].set_value("ets").run(timeout=30)
    ui.selectbox[1].set_value("validation").run(timeout=30)
    ui.selectbox[2].set_value("TX_1").run(timeout=30)
    ui.selectbox[3].select_index(1).run(timeout=30)
    assert not ui.exception and ui.metric[0].value == "28/28"
    assert ui.selectbox[0].value == "ets" and ui.selectbox[1].value == "validation"
    row = ui.selectbox[3].value
    run = read_baseline_run(paths["BASELINE"])
    expected = read_forecast(paths["BASELINE"] / "validation/ets", run.series_count, run.dates["validation"], row)
    np.testing.assert_array_equal(ui.dataframe[0].value["forecast"], expected)

    ui.radio[0].set_value("Streaming").run(timeout=30)
    assert not ui.exception and len(ui.metric) == 3
    assert "Forecast Streaming chưa đủ" in ui.info[0].value



def test_stream_timestamps_read_iso8601_with_mixed_precision(paths, tmp_path):
    source = paths["BENCHMARK"].read_text(encoding="utf-8-sig")
    rows = source.splitlines()
    first = rows[1].split(",")
    first[1] = pd.Timestamp(first[1]).floor("s").isoformat()
    rows[1] = ",".join(first)
    path = tmp_path / "mixed-precision.csv"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    assert len(read_stream_benchmark(path)) == len(rows) - 1
