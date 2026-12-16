"""Dashboard Live fixtures. These outputs are not Streaming experiments."""

from pathlib import Path
import sys

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.data_sources import (
    DataError, completed_stream_batches, read_observed_through, read_stream_benchmark, valid_stream_batch,
)

ROOT = Path(__file__).resolve().parents[2]
SERIES = "FOODS_1_002_CA_1_evaluation"


def forecast_batch(folder, batch_id, event, *, items=("FOODS_1_001", "FOODS_1_002")):
    target = pd.Timestamp(event) + pd.Timedelta(days=28)
    data = pd.DataFrame({
        "id": [f"{item}_CA_1_evaluation" for item in items],
        "item_id": items,
        "store_id": "CA_1",
        "date": event,
        "target_date": target.date().isoformat(),
        "y_pred": 2.0,
        "latency_ms": 100.0 + batch_id,
    })
    data.to_parquet(folder / f"batch_{batch_id}.parquet", index=False)
    count = len(data)
    return {
        "model": "fixture-only", "batch_id": batch_id, "ts_utc": f"2026-01-01T00:00:{batch_id:02}+00:00",
        "rows_in": count, "rows_scored": count, "rows_skipped_no_history": 0, "phase": "forecast",
        "latency_p50_ms": 100.0 + batch_id, "latency_p95_ms": 100.0 + batch_id, "latency_max_ms": 100.0 + batch_id,
        "elapsed_s": 1.0, "throughput_rows_per_s": float(count),
    }


@pytest.fixture
def run_files(tmp_path):
    forecast_dir = tmp_path / "forecasts"
    forecast_dir.mkdir()
    first = forecast_batch(forecast_dir, 1, "2016-03-28")
    second = forecast_batch(forecast_dir, 2, "2016-03-29", items=("FOODS_1_000", "FOODS_1_002"))
    benchmark = tmp_path / "streaming_benchmark_v2.csv"
    pd.DataFrame([first, second]).to_csv(benchmark, index=False)
    return forecast_dir, benchmark


def test_live_pairing_rejects_partial_csv_and_wrong_run_parquet_and_reuses_cache(run_files):
    forecasts, benchmark = run_files
    records = benchmark.read_bytes().splitlines(keepends=True)
    benchmark.write_bytes(b"".join(records[:-1]) + records[-1][:34])
    assert list(completed_stream_batches(forecasts, read_stream_benchmark(benchmark), live=True)) == [1]

    second = forecasts / "batch_2.parquet"
    genuine = pd.read_parquet(second)
    second.write_bytes(b"PAR1")
    benchmark.write_bytes(b"".join(records))
    batches = read_stream_benchmark(benchmark)
    assert list(completed_stream_batches(forecasts, batches, live=True)) == [1]
    genuine.assign(latency_ms=1.0).to_parquet(second, index=False)
    assert list(completed_stream_batches(forecasts, batches, live=True)) == [1]
    genuine.to_parquet(second, index=False)
    assert list(completed_stream_batches(forecasts, batches, live=True)) == [1, 2]
    hits = valid_stream_batch.cache_info().hits
    assert list(completed_stream_batches(forecasts, batches, live=True)) == [1, 2]
    assert valid_stream_batch.cache_info().hits - hits == 2
    with benchmark.open("ab") as sink:
        sink.write(records[-1])
    with pytest.raises(DataError, match="trùng"):
        read_stream_benchmark(benchmark)


def test_live_refresh_preserves_filters_and_uses_watermark(run_files, monkeypatch):
    forecasts, benchmark = run_files
    run = forecasts.parent
    records = benchmark.read_bytes().splitlines(keepends=True)
    benchmark.write_bytes(b"".join(records[:-1]))
    actual_dir = run / "actual"
    partition = actual_dir / "store_id=CA_1"
    partition.mkdir(parents=True)
    pd.DataFrame({
        "id": [SERIES, SERIES],
        "date": [pd.Timestamp("2016-04-25").date(), pd.Timestamp("2016-04-26").date()],
        "sales": [7, 99],
    }).to_parquet(partition / "actual.parquet", index=False)
    app = ROOT / "dashboard/app.py"
    monkeypatch.syspath_prepend(str(app.parent))
    monkeypatch.setattr(sys, "argv", [str(app), "--baseline", str(run / "missing"),
                                      "--actual", str(actual_dir), "--live-run", str(run),
                                      "--live-refresh-seconds", "2"])
    ui = AppTest.from_file(app).run(timeout=30)
    ui.sidebar.radio[0].set_value("Streaming").run(timeout=30)
    assert not ui.exception and "gần nhất #1" in " ".join(x.value for x in ui.caption)
    assert ui.sidebar.radio[1].value == "Live" and not ui.button
    ui.main.selectbox[1].set_value(SERIES).run(timeout=30)
    assert ui.dataframe[0].value["actual"].isna().all()
    assert ui.dataframe[0].value["rolling_mae"].isna().all()

    benchmark.write_bytes(b"".join(records))
    (run / "actual-observed-through.txt").write_text("2016-04-25\n", encoding="utf-8")
    # AppTest triggers the same render; browser testing covers the wall-clock timer.
    ui.run(timeout=30)
    assert not ui.exception and "gần nhất #2" in " ".join(x.value for x in ui.caption)
    assert ui.main.selectbox[0].value == "CA_1" and ui.main.selectbox[1].value == SERIES
    data = ui.dataframe[0].value
    assert data["forecast"].tolist() == [2.0, 2.0]
    assert data["actual"].dropna().tolist() == [7]
    assert data["absolute_error"].dropna().tolist() == [5]
    assert data["rolling_mae"].isna().all()


def test_invalid_watermark_fails_closed(tmp_path):
    path = tmp_path / "actual-observed-through.txt"
    path.write_text("20160425", encoding="utf-8")
    with pytest.raises(DataError, match="YYYY-MM-DD"):
        read_observed_through(path)
