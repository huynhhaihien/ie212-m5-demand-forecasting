"""Integration checks using the team handoff and published benchmark."""

import math
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.data_sources import (
    DataError, read_stream_benchmark, read_stream_forecast_csv, replay_store_summary, stream_forecast_frame,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def handoff():
    path = os.getenv("M5_DASH_TEST_STREAM_CSV")
    if not path:
        pytest.skip("Set M5_DASH_TEST_STREAM_CSV to the CA_1 handoff.")
    batches = read_stream_benchmark(ROOT / "streaming/streaming_benchmark_v2.csv", "v2")
    return Path(path), batches


def test_ca1_handoff_matches_parity_and_etl(handoff):
    path, batches = handoff
    rows = read_stream_forecast_csv(path, batches)
    assert len(rows) == 85_372 and rows["id"].nunique() == 3_049
    assert rows["store_id"].eq("CA_1").all() and "batch_id" not in rows
    assert rows.groupby("id").size().eq(28).all()
    assert tuple(rows["target_date"].agg(["min", "max"])) == (
        pd.Timestamp("2016-04-25"), pd.Timestamp("2016-05-22"),
    )

    sample = pd.read_csv(ROOT / "streaming/parity_check_v2_100_samples.csv",
                         parse_dates=["date", "target_date"], float_precision="round_trip")
    matches = sample.merge(rows, on=["id", "date", "target_date"], validate="one_to_one")
    assert len(matches) == len(sample) == 100
    np.testing.assert_array_equal(matches["y_pred_x"], matches["y_pred_y"])
    np.testing.assert_array_equal(matches["latency_ms_x"], matches["latency_ms_y"])

    actual = os.getenv("M5_DASH_TEST_ACTUAL")
    if not actual:
        pytest.skip("Set M5_DASH_TEST_ACTUAL to compare the delivered y_true to ETL.")
    dataset = ds.dataset(actual, format="parquet", partitioning="hive")
    first, last = rows["target_date"].agg(["min", "max"]).dt.date
    selected = (ds.field("store_id") == "CA_1") & (ds.field("date") >= first) & (ds.field("date") <= last)
    sales = dataset.to_table(columns=["store_id", "id", "date", "sales"], filter=selected,
                             batch_size=8192, batch_readahead=1, fragment_readahead=1).to_pandas()
    sales["target_date"] = pd.to_datetime(sales.pop("date"))
    paired = rows.merge(sales, on=["store_id", "id", "target_date"], validate="one_to_one")
    assert len(paired) == len(rows)
    np.testing.assert_array_equal(paired["y_true"], paired["sales"])

    series = rows.loc[rows["id"].eq("FOODS_1_001_CA_1_evaluation")]
    delivered = stream_forecast_frame(series, "v2", Path(actual))
    etl = stream_forecast_frame(series.drop(columns="y_true"), "v2", Path(actual))
    pd.testing.assert_frame_equal(delivered, etl, check_dtype=False)
    assert delivered["rolling_mae"].notna().sum() == 22
    expected = (series["y_true"] - series["y_pred"]).abs().iloc[-7:].mean()
    assert delivered["rolling_mae"].iat[-1] == pytest.approx(expected)


def test_csv_validates_batch_ids_and_rejects_unmatched_benchmark(handoff, tmp_path):
    path, batches = handoff
    source = pd.read_csv(path)
    last = batches.loc[batches["has_forecast"]].tail(1)
    # This real export's final day occupies the entire last forecast batch.
    copied = source.loc[source["date"].eq("2016-04-24")].assign(batch_id=105)
    temporary = tmp_path / "forecast.csv"
    copied.to_csv(temporary, index=False)
    assert len(read_stream_forecast_csv(temporary, last)) == 3049
    with pytest.raises(DataError, match="rows_scored"):
        read_stream_forecast_csv(temporary, batches)
    copied.assign(batch_id=999).to_csv(temporary, index=False)
    with pytest.raises(DataError, match="batch_id"):
        read_stream_forecast_csv(temporary, last)
    copied.iloc[:-1].to_csv(temporary, index=False)
    with pytest.raises(DataError, match="rows_scored"):
        read_stream_forecast_csv(temporary, last)


def test_ca1_replay_daily_sales_and_rmse(handoff):
    path, batches = handoff
    rows = read_stream_forecast_csv(path, batches)
    daily, _, _ = replay_store_summary(rows, "CA_1")
    assert len(daily) == 28 and daily["series_count"].eq(3049).all()
    assert daily["target_date"].tolist() == list(pd.date_range("2016-04-25", "2016-05-22"))
    raw = pd.read_csv(path).groupby("target_date")
    for result in daily.itertuples(index=False):
        day = raw.get_group(result.target_date.date().isoformat())
        assert result.y_pred == pytest.approx(math.fsum(day["y_pred"]), abs=1e-8)
        assert result.y_true == sum(day["y_true"])
        errors = ((predicted - actual)**2 for predicted, actual in zip(day["y_pred"], day["y_true"]))
        assert result.rmse == pytest.approx(math.sqrt(math.fsum(errors) / len(day)), abs=1e-10)


def test_ca1_replay_latency_percentiles_use_all_forecast_rows(handoff):
    path, batches = handoff
    rows = read_stream_forecast_csv(path, batches)
    _, p50, p95 = replay_store_summary(rows, "CA_1")
    latencies = sorted(pd.read_csv(path, float_precision="round_trip")["latency_ms"])

    def interpolate(percentile):
        rank = (len(latencies) - 1) * percentile
        lower = math.floor(rank)
        return latencies[lower] + (rank - lower) * (latencies[lower + 1] - latencies[lower])

    assert (p50, p95) == pytest.approx((interpolate(0.5), interpolate(0.95)), abs=1e-8)
    assert (round(p50), round(p95)) == (1433, 2612)


def test_ca1_handoff_replay_ui(handoff, tmp_path, monkeypatch):
    path, _ = handoff
    app = ROOT / "dashboard/app.py"
    monkeypatch.syspath_prepend(str(app.parent))
    monkeypatch.setattr(sys, "argv", [str(app), "--baseline", str(tmp_path / "missing"),
                                      "--streaming-forecast-csv", str(path)])
    ui = AppTest.from_file(app).run(timeout=30)
    ui.radio[0].set_value("Streaming").run(timeout=30)
    assert not ui.exception and not ui.error
    assert ui.sidebar.selectbox[0].value == "v2" and ui.main.selectbox[0].value == "CA_1"
    assert len(ui.main.selectbox[1].options) == 3049
    assert ui.metric[0].value == "2.407,3 dòng/s" and ui.metric[3].value == "28/28"
    assert ui.metric[5].value != "—"
    assert len(ui.dataframe[0].value) == 28
    assert [metric.value for metric in ui.metric[-2:]] == ["1.433 ms", "2.612 ms"]
    assert len(ui.dataframe[1].value) == 28
    ui.main.selectbox[1].set_value("FOODS_1_002_CA_1_evaluation").run(timeout=30)
    assert not ui.exception and ui.metric[3].value == "28/28"
    assert ui.main.selectbox[1].value == "FOODS_1_002_CA_1_evaluation"
    assert ui.dataframe[1].value["series_count"].eq(3049).all()
    ui.sidebar.selectbox[0].set_value("v1").run(timeout=30)
    assert not ui.exception and len(ui.metric) == 3
