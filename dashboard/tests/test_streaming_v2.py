"""Compatibility checks against the two published Streaming CSVs."""

from datetime import date
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.data_sources import (
    DataError, completed_stream_batches, normalize_stream_forecasts, read_stream_benchmark,
    read_stream_series, stream_forecast_frame,
)

ROOT = Path(__file__).resolve().parents[2]
STREAM = ROOT / "streaming"


def test_published_benchmarks_and_last_v2_kpis():
    old = read_stream_benchmark(STREAM / "streaming_benchmark.csv", "v1")
    new = read_stream_benchmark(STREAM / "streaming_benchmark_v2.csv", "v2")
    assert len(old) == 14 and old["has_forecast"].sum() == 10
    assert len(new) == 105 and new["phase"].value_counts().to_dict() == {"warmup": 88, "forecast": 17}
    assert new["has_forecast"].sum() == 17
    assert new["rows_scored"].sum() == 85372 and new["rows_skipped_no_history"].sum() == 0
    latest = new.loc[new["has_forecast"]].iloc[-1]
    assert (latest.batch_id, latest.throughput_rows_per_s, latest.latency_p50_ms, latest.latency_p95_ms) == (
        105, 2407.3, 2597.8, 2676.4,
    )
    assert latest.model == "v2_table1_s28"
    with pytest.raises(DataError, match="khác nguồn"):
        read_stream_benchmark(STREAM / "streaming_benchmark_v2.csv", "v1")


def test_csv_unfinished_tail_and_no_duplicate_batches(tmp_path):
    benchmark = tmp_path / "benchmark.csv"
    original = (STREAM / "streaming_benchmark_v2.csv").read_bytes().rstrip(b"\r\n").splitlines()
    benchmark.write_bytes(b"\n".join(original[:-1]) + b"\n" + original[-1][:18])
    assert len(read_stream_benchmark(benchmark)) == 104
    benchmark.write_bytes(b"\n".join(original) + b"\n" + original[-1] + b"\n")
    with pytest.raises(DataError, match="trùng"):
        read_stream_benchmark(benchmark)
    benchmark.write_bytes(b"\n".join([*original[:-2], original[-1], original[-2]]) + b"\n")
    with pytest.raises(DataError, match="phase sai"):
        read_stream_benchmark(benchmark)
    switched = original[-1].replace(b"v2_table1_s28", b"other_model", 1)
    benchmark.write_bytes(b"\n".join([*original[:-1], switched]) + b"\n")
    with pytest.raises(DataError, match="một model"):
        read_stream_benchmark(benchmark)


@pytest.fixture
def v2_sample():
    frame = pd.read_csv(STREAM / "parity_check_v2_100_samples.csv")
    ids = frame["id"].str.extract(r"^(?P<item_id>.+)_(?P<store_id>[A-Z]{2}_\d+)_evaluation$")
    return frame.join(ids)


def test_all_published_v2_sample_keys_join_actual(v2_sample):
    import os

    actual_dir = os.getenv("M5_DASH_TEST_ACTUAL")
    if not actual_dir:
        pytest.skip("Set M5_DASH_TEST_ACTUAL to the accepted ETL Parquet.")
    rows = normalize_stream_forecasts(v2_sample, "v2")
    assert len(rows) == 100
    assert rows["store_id"].eq("CA_1").all()
    assert (rows["target_date"] - rows["event_date"]).dt.days.eq(28).all()
    assert not rows.duplicated(["store_id", "id", "target_date"]).any()
    actuals = ds.dataset(actual_dir, format="parquet", partitioning="hive")
    days = rows["target_date"].dt.date.unique().tolist()
    selected = (ds.field("store_id") == "CA_1") & ds.field("id").isin(rows.id.tolist()) & ds.field("date").isin(days)
    sales = actuals.to_table(columns=["store_id", "id", "date", "sales"], filter=selected).to_pandas()
    sales["target_date"] = pd.to_datetime(sales["date"])
    result = rows.merge(sales, on=["store_id", "id", "target_date"], validate="one_to_one")
    assert len(result) == 100 and result["sales"].notna().all()

    sample = v2_sample.loc[v2_sample["id"] == "HOUSEHOLD_1_393_CA_1_evaluation"]
    replay = stream_forecast_frame(sample, "v2", Path(actual_dir))
    assert replay.at[0, "actual"] == 1
    assert replay.at[0, "event_date"] == pd.Timestamp("2016-04-15")
    assert replay.at[0, "date"] == pd.Timestamp("2016-05-13")
    assert pd.isna(replay.at[0, "rolling_mae"])
    live = stream_forecast_frame(sample, "v2", Path(actual_dir), replay=False, observed_through=date(2016, 5, 12))
    assert live[["actual", "absolute_error", "rolling_mae"]].isna().all().all()


def test_key_validation_rejects_wrong_store_target_and_duplicate(v2_sample):
    for malformed in (
        v2_sample.assign(store_id="CA_2"),
        v2_sample.assign(target_date=v2_sample["date"]),
        pd.concat([v2_sample, v2_sample.iloc[:1]], ignore_index=True),
    ):
        with pytest.raises(DataError, match="khóa"):
            normalize_stream_forecasts(malformed, "v2")


def test_replay_requires_finished_batch_and_correct_schema(tmp_path, v2_sample):
    # A disposable Parquet subset of genuine published predictions, not a run artifact.
    batches = read_stream_benchmark(STREAM / "streaming_benchmark_v2.csv")
    batches = batches.loc[batches["has_forecast"]].tail(1).copy()
    batch_id = int(batches["batch_id"].iat[0])
    batches["rows_scored"] = len(v2_sample)
    output = tmp_path / f"batch_{batch_id}.parquet"
    other = tmp_path / f"batch_{batch_id + 1}.parquet"
    v2_sample.to_parquet(other, index=False)
    assert completed_stream_batches(tmp_path, batches) == {}
    output.write_bytes(b"PAR1")
    assert completed_stream_batches(tmp_path, batches) == {}
    v2_sample.drop(columns="target_date").to_parquet(output, index=False)
    assert completed_stream_batches(tmp_path, batches) == {}
    v2_sample.iloc[:-1].to_parquet(output, index=False)
    assert completed_stream_batches(tmp_path, batches) == {}
    v2_sample.assign(batch_id=batch_id + 1).to_parquet(output, index=False)
    assert completed_stream_batches(tmp_path, batches) == {}
    v2_sample.to_parquet(output, index=False)
    ready = completed_stream_batches(tmp_path, batches)
    assert ready == {batch_id: output}
    result = read_stream_series(ready, "v2", tmp_path / "missing-actuals", "CA_1", v2_sample["id"].iat[0])
    np.testing.assert_allclose(result["forecast"], [v2_sample["y_pred"].iat[0]])
    assert result[["actual", "absolute_error", "rolling_mae"]].isna().all().all()


def test_stream_ui_defaults_to_v2_and_can_switch_back(monkeypatch, tmp_path):
    app = ROOT / "dashboard/app.py"
    monkeypatch.syspath_prepend(str(app.parent))
    monkeypatch.setattr(sys, "argv", [str(app), "--baseline", str(tmp_path / "missing")])
    ui = AppTest.from_file(app).run(timeout=30)
    assert not ui.exception and "Thiếu Full Baseline" in ui.warning[0].value
    ui.radio[0].set_value("Streaming").run(timeout=30)
    assert not ui.exception and ui.selectbox[0].value == "v2"
    assert [metric.value for metric in ui.metric] == ["2.407,3 dòng/s", "2.597,8 ms", "2.676,4 ms"]
    assert "0/17" in ui.info[0].value
    ui.selectbox[0].set_value("v1").run(timeout=30)
    assert not ui.exception and ui.selectbox[0].value == "v1"
    assert [metric.value for metric in ui.metric] == ["2.583,2 dòng/s", "4.498,8 ms", "5.998,0 ms"]
    assert "0/10" in ui.info[0].value



def test_v1_parquet_uses_saved_actual_and_keeps_missing_day(tmp_path):
    sample = pd.read_csv(STREAM / "parity_check_100_samples.csv").rename(columns={
        "store_id_stream": "store_id", "date_str": "date", "sales_stream": "sales",
    })
    series_id = sample["id"].value_counts().idxmax()
    rows = sample.loc[sample["id"].eq(series_id), ["id", "store_id", "date", "sales", "y_pred"]].sort_values("date")
    rows["item_id"] = rows["id"].str.extract(r"^(.+)_[A-Z]{2}_\d+_evaluation$")[0]
    rows["latency_ms"] = np.nan  # Latency is absent from this published v1 parity sample.
    missing_index = rows.index[1]
    source = rows.drop(index=missing_index)
    batches = read_stream_benchmark(STREAM / "streaming_benchmark.csv").query("has_forecast").head(1).copy()
    batch_id = int(batches["batch_id"].iat[0])
    batches["rows_scored"] = len(source)
    path = tmp_path / f"batch_{batch_id}.parquet"
    source.to_parquet(path, index=False)
    ready = completed_stream_batches(tmp_path, batches)
    assert ready == {batch_id: path}
    data = read_stream_series(ready, "v1", tmp_path, rows["store_id"].iat[0], series_id)
    np.testing.assert_array_equal(data["actual"].dropna(), source["sales"])
    assert data["date"].eq(data["event_date"]).sum() == len(source)
    gap = data.loc[data["date"] == pd.Timestamp(rows.at[missing_index, "date"])].iloc[0]
    assert pd.isna(gap["actual"]) and pd.isna(gap["forecast"])
    assert data["rolling_mae"].isna().all()
