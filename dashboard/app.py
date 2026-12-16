"""Streamlit Dashboard cho dự báo và benchmark M5."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import altair as alt
import pandas as pd
import pyarrow as pa
import streamlit as st

from data_sources import (
    DataError,
    STREAM_KEYS,
    STREAM_PHASE,
    completed_stream_batches,
    file_signature,
    forecast_frame,
    read_actuals,
    read_baseline_run,
    read_forecast,
    read_json,
    read_observed_through,
    read_series_order,
    read_stream_benchmark,
    read_stream_forecast_csv,
    read_stream_rows,
    read_stream_series,
    replay_store_summary,
    stream_catalog,
    stream_csv_version,
    stream_forecast_frame,
)

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"seasonal_naive": "Seasonal Naive", "ets": "ETS"}
FOLDS = {"test": "Test", "validation": "Validation"}
ACTUAL_BLUE = "#285DB2"
FORECAST_ORANGE = "#A84824"
ERROR_PLUM = "#773951"
WARMUP_SLATE = "#8C9DB2"
SALES_COLOR = alt.Scale(domain=["Thực tế", "Dự báo"], range=[ACTUAL_BLUE, FORECAST_ORANGE])
SALES_DASH = alt.Scale(domain=["Thực tế", "Dự báo"], range=[[1, 0], [7, 4]])
INPUT_ERRORS = (OSError, ValueError, TypeError, KeyError, pa.ArrowException)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "work/baseline-full")
    parser.add_argument("--actual", type=Path, default=ROOT / "work/parquet/m5_sales_long")
    parser.add_argument("--streaming-benchmark", type=Path)
    forecasts = parser.add_mutually_exclusive_group()
    forecasts.add_argument("--streaming-forecasts", type=Path)
    forecasts.add_argument("--streaming-forecast-csv", type=Path)
    parser.add_argument("--etl-benchmark", type=Path, default=ROOT / "etl/etl_benchmark.csv")
    parser.add_argument("--wrmsse-checks", type=Path)
    parser.add_argument("--live-run", type=Path, help="Thư mục chứa output của một lượt Streaming v2.")
    parser.add_argument("--live-refresh-seconds", type=int, default=5)
    args = parser.parse_args()
    if args.live_refresh_seconds < 1:
        parser.error("--live-refresh-seconds phải từ 1 giây trở lên.")
    return args


@st.cache_data(ttl=60, max_entries=8)
def cached_order(directory: Path, series_count: int) -> pd.DataFrame:
    return read_series_order(directory, series_count)


@st.cache_data(ttl=60, max_entries=32)
def selected_series(directory, parquet_dir, store, series_id, start, end, count, row):
    dates = pd.date_range(start, end, freq="D")
    forecast = read_forecast(directory, count, dates, row)
    actual = read_actuals(parquet_dir, store, series_id, dates)
    return forecast_frame(dates, actual, forecast)


def display(value, digits=2) -> str:
    if pd.isna(value):
        return "—"
    return f"{value:,.{digits}f}".translate(str.maketrans({",": ".", ".": ","}))


def chart(spec, height=242):
    spec = (
        spec.properties(height=height)
        .configure(background="#FFFFFF")
        .configure_view(stroke=None)
        .configure_axis(
            labelColor="#35485D", titleColor="#26394E",
            labelFontSize=13, titleFontSize=13, titlePadding=9,
            gridColor="#E0E6EE", domain=False, ticks=False, labelPadding=7,
        )
        .configure_legend(
            labelColor="#26394E", labelFontSize=13,
            orient="top", direction="horizontal", symbolStrokeWidth=3,
        )
    )
    st.altair_chart(spec, width="stretch", theme=None)


def invalid(label: str, error: Exception) -> None:
    if isinstance(error, FileNotFoundError):
        st.warning(f"Thiếu {label}. Kiểm tra đường dẫn cấu hình trong README.")
    else:
        st.error(f"Không đọc được {label}. {error}")


def forecast_view(args: argparse.Namespace) -> None:
    try:
        run = read_baseline_run(args.baseline)
        with st.sidebar:
            st.markdown("#### Bộ lọc dự báo")
            models = list(run.models)
            model = st.selectbox("Mô hình", models, format_func=lambda k: MODELS.get(k, k))
            fold = st.selectbox("Cửa sổ", ["test", "validation"], format_func=FOLDS.get)
            directory = args.baseline / fold / model
            order = cached_order(directory, run.series_count)
            store = st.selectbox("Cửa hàng", sorted(order["store_id"].unique()))
            choices = order.loc[order["store_id"] == store]
            product = st.selectbox("Chuỗi sản phẩm", choices.index.tolist(),
                                   format_func=lambda i: choices.at[i, "item_id"],
                                   key=f"product-{store}")
        series_id = str(choices.at[product, "series_id"])
        dates = run.dates[fold]
        data = selected_series(
            directory, args.actual, store, series_id,
            dates[0].date().isoformat(), dates[-1].date().isoformat(), run.series_count, product,
        )
    except INPUT_ERRORS as error:
        invalid("Full Baseline hoặc Batch ETL Parquet", error)
        return

    st.subheader("Batch Forecast")
    st.caption(f"{series_id} · {MODELS.get(model, model)} / {FOLDS[fold]} · "
               f"{dates[0]:%d/%m/%Y} – {dates[-1]:%d/%m/%Y}")
    forecast_charts(data, "Nguồn: Batch ETL Parquet và ma trận Full Baseline.")


def forecast_charts(data: pd.DataFrame, source: str) -> None:
    matched = int(data["absolute_error"].count())
    last_mae = data["rolling_mae"].iloc[-1]
    with st.container(key="forecast-kpis"):
        one, two, three = st.columns(3, gap="small")
        one.metric("Ngày đã đối chiếu", f"{matched}/{len(data)}")
        two.metric("MAE cửa sổ (sản phẩm)", display(data["absolute_error"].mean()), help="Trung bình trên ngày có actual.")
        three.metric("MAE 7 ngày cuối (sản phẩm)", display(last_mae), help="Đơn vị sản phẩm; cần 7 ngày liên tục.")
    if matched < len(data):
        st.warning("Một số ngày thiếu actual hoặc forecast. MAE trượt cần đủ 7 cặp ngày liên tục.")

    date_fields = ["date", "event_date"] if "event_date" in data else ["date"]
    date_title = "Ngày đích" if "event_date" in data else "Ngày bán hàng"
    date_axis = alt.X("date:T", title=date_title, axis=alt.Axis(format="%d/%m", tickCount=5))
    left, right = st.columns([1.65, 1], gap="medium")
    with left, st.container(border=True, key="chart-actual"):
        st.markdown("#### Actual vs Forecast")
        st.html("""
            <div class="m5-chart-key" aria-label="Chú thích biểu đồ">
              <span><i class="m5-key-actual"></i>Thực tế</span>
              <span><i class="m5-key-forecast"></i>Dự báo</span>
            </div>
        """)
        labeled = data.rename(columns={"actual": "Thực tế", "forecast": "Dự báo"})
        lines = labeled.melt(date_fields, value_vars=["Thực tế", "Dự báo"], var_name="series", value_name="units")
        tooltip = [alt.Tooltip("date:T", title=date_title, format="%d/%m/%Y"),
                   alt.Tooltip("series:N", title="Nguồn"), alt.Tooltip("units:Q", title="Sản phẩm", format=".2f")]
        if "event_date" in date_fields:
            tooltip.append(alt.Tooltip("event_date:T", title="Ngày sự kiện", format="%d/%m/%Y"))
        spec = alt.Chart(lines).mark_line(
            point=alt.OverlayMarkDef(size=28), strokeWidth=2.8, invalid="break-paths-show-domains",
        )
        chart(spec.encode(
            x=date_axis, y=alt.Y("units:Q", title="Số sản phẩm"),
            color=alt.Color("series:N", legend=None, scale=SALES_COLOR),
            strokeDash=alt.StrokeDash("series:N", legend=None, scale=SALES_DASH),
            tooltip=tooltip,
        ))
        st.caption(source)
    with right, st.container(border=True, key="chart-mae"):
        st.markdown("#### Rolling MAE 7 ngày")
        spec = alt.Chart(data).mark_area(
            color=ERROR_PLUM, opacity=.16, line={"color": ERROR_PLUM, "strokeWidth": 2.7},
            invalid="break-paths-show-domains",
        )
        chart(spec.encode(
            x=date_axis, y=alt.Y("rolling_mae:Q", title="MAE (sản phẩm)", scale=alt.Scale(zero=True)),
            tooltip=[alt.Tooltip("date:T", title="Ngày", format="%d/%m/%Y"),
                     alt.Tooltip("rolling_mae:Q", title="MAE 7 ngày", format=".2f")],
        ))
        st.caption("Trung bình sai số tuyệt đối theo 7 ngày có cặp actual và forecast.")
    with st.expander("Dữ liệu theo ngày"):
        st.dataframe(data, hide_index=True, width="stretch", column_config={
            "date": st.column_config.DatetimeColumn(date_title, format="DD/MM/YYYY"),
            "event_date": st.column_config.DatetimeColumn("Ngày sự kiện", format="DD/MM/YYYY"),
            "actual": st.column_config.NumberColumn("Thực tế", format="%.2f"),
            "forecast": st.column_config.NumberColumn("Dự báo", format="%.2f"),
            "absolute_error": st.column_config.NumberColumn("Sai số tuyệt đối", format="%.3f"),
            "rolling_mae": st.column_config.NumberColumn("MAE 7 ngày", format="%.3f"),
        })


@st.cache_data(max_entries=8, show_spinner=False)
def live_catalog(files):
    return stream_catalog({batch_id: path for batch_id, path, _ in files})


@st.cache_data(max_entries=24, show_spinner=False)
def live_rows(files, store, series_id):
    ready = {batch_id: path for batch_id, path, _ in files}
    return read_stream_rows(ready, "v2", store, series_id)


def stream_select(container, label, options, *, key, format_func=str):
    # Keep a preference even if the widget disappears while a run has no readable batches.
    options = list(options)
    preference = f"selection-{key}"
    previous = st.session_state.get(preference)
    selected = container.selectbox(label, options, format_func=format_func, key=key,
                                   index=options.index(previous) if previous in options else 0)
    st.session_state[preference] = selected
    return selected


def streaming_forecast_view(args, version, ready, expected, csv_rows=None, *, live=False) -> None:
    if csv_rows is None and not expected:
        st.info("Chưa có batch có dự báo để ghép Parquet.")
        return
    if csv_rows is None and len(ready) < expected:
        st.info(f"Forecast Streaming chưa đủ: {len(ready)}/{expected} batch có Parquet hoàn chỉnh. "
                "Các biểu đồ benchmark vẫn dùng CSV đã lưu.")
    if csv_rows is None and not ready:
        return

    st.subheader(f"Dự báo Streaming · {'Live' if live else 'Replay'}")
    try:
        if live:
            files = tuple((batch_id, path, file_signature(path)) for batch_id, path in ready.items())
            catalog = live_catalog(files)
        elif csv_rows is None:
            catalog = stream_catalog(ready)
        else:
            catalog = csv_rows[STREAM_KEYS].drop_duplicates().sort_values(["store_id", "item_id", "id"])
        left, right = st.columns(2)
        namespace = f"live-{args.live_run}" if live else "stream"
        store = stream_select(left, "Cửa hàng Streaming", sorted(catalog["store_id"].unique()),
                              key=f"{namespace}-store")
        options = catalog.loc[catalog["store_id"].eq(store)].set_index("id")["item_id"]
        series_id = stream_select(right, "Chuỗi sản phẩm Streaming", options.index, format_func=options.get,
                                  key=f"{namespace}-series-{version}-{store}")
        if live:
            try:
                observed = read_observed_through(args.live_run / "actual-observed-through.txt")
                st.caption(f"Actual đã quan sát đến {observed:%d/%m/%Y}.")
            except FileNotFoundError:
                observed = None
                st.info("Đang chờ mốc ngày actual đã quan sát.")
            except (OSError, ValueError) as error:
                observed = None
                invalid("mốc ngày actual", error)
            data = stream_forecast_frame(live_rows(files, store, series_id), version, args.actual,
                                         replay=False, observed_through=observed)
            source = "Forecast Parquet v2 · Live"
            actual_source = "ETL Parquet đến mốc actual"
        elif csv_rows is None:
            data = read_stream_series(ready, version, args.actual, store, series_id)
            source = f"Forecast Parquet {version}"
            actual_source = "cột sales trong Parquet v1" if version == "v1" else "Batch ETL Parquet"
        else:
            selected = csv_rows.loc[csv_rows["store_id"].eq(store) & csv_rows["id"].eq(series_id)]
            data = stream_forecast_frame(selected, version, args.actual)
            source = f"Forecast CSV v2 · {args.streaming_forecast_csv.name} · y_pred theo target_date"
            actual_source = "cột y_true theo ngày đích" if "y_true" in selected else "Batch ETL Parquet"
    except INPUT_ERRORS as error:
        invalid("Forecast Streaming", error)
        return

    first, last = data["date"].iloc[[0, -1]]
    st.caption(f"{series_id} · Ngày đích {first:%d/%m/%Y} – {last:%d/%m/%Y}.")
    forecast_charts(data, f"{source} · Actual: {actual_source}.")


def ca1_replay_view(rows: pd.DataFrame, source: Path) -> None:
    daily, p50, p95 = replay_store_summary(rows, "CA_1")
    first, last = daily["target_date"].iloc[[0, -1]]
    st.subheader("Tổng hợp cửa hàng CA_1")
    st.caption(f"CA_1 · Ngày đích {first:%d/%m} – {last:%d/%m/%Y} · Tất cả chuỗi CA_1 trong CSV")
    with st.container(key="latency-kpis"):
        left, right = st.columns(2, gap="small")
        left.metric("Latency p50 toàn lượt dự báo", f"{display(p50, 0)} ms")
        right.metric("Latency p95 toàn lượt dự báo", f"{display(p95, 0)} ms")
        st.caption(f"Nguồn: {source.name} · Percentile trên {display(daily['series_count'].sum(), 0)} "
                   "giá trị latency_ms của các dòng dự báo CA_1.")

    date_axis = alt.X("target_date:T", title="Ngày đích", axis=alt.Axis(format="%d/%m", tickCount=5))
    date_tip = alt.Tooltip("target_date:T", title="Ngày đích", format="%d/%m/%Y")
    left, right = st.columns([1.65, 1], gap="medium")
    with left, st.container(border=True, key="chart-sales"):
        st.markdown("#### Tổng doanh số theo ngày")
        totals = daily.rename(columns={"y_pred": "Dự báo", "y_true": "Thực tế"}).melt(
            ["target_date", "series_count"], value_vars=["Thực tế", "Dự báo"],
            var_name="series", value_name="units",
        )
        chart(alt.Chart(totals).mark_line(point=alt.OverlayMarkDef(size=28), strokeWidth=2.8).encode(
            x=date_axis, y=alt.Y("units:Q", title="Số sản phẩm"),
            color=alt.Color("series:N", title=None, scale=SALES_COLOR),
            strokeDash=alt.StrokeDash("series:N", title=None, scale=SALES_DASH),
            tooltip=[date_tip, alt.Tooltip("series:N", title="Chỉ số"),
                     alt.Tooltip("units:Q", title="Tổng doanh số", format=",.2f")],
        ))
        st.caption("Tổng y_pred và y_true của tất cả chuỗi CA_1 trong CSV theo từng ngày đích.")
    with right, st.container(border=True, key="chart-rmse"):
        st.markdown("#### RMSE theo ngày")
        chart(alt.Chart(daily).mark_line(color=ERROR_PLUM, point=alt.OverlayMarkDef(size=31),
                                        strokeWidth=2.8).encode(
            x=date_axis, y=alt.Y("rmse:Q", title="RMSE (sản phẩm)", scale=alt.Scale(zero=True)),
            tooltip=[date_tip, alt.Tooltip("rmse:Q", title="RMSE", format=".4f"),
                     alt.Tooltip("series_count:Q", title="Số chuỗi", format=",")],
        ))
        st.caption("Căn bậc hai trung bình bình phương sai số giữa y_pred và y_true của các chuỗi trong ngày.")
    with st.expander("Số liệu CA_1 theo ngày đích"):
        st.dataframe(daily, hide_index=True, width="stretch", column_config={
            "target_date": st.column_config.DatetimeColumn("Ngày đích", format="DD/MM/YYYY"),
            "y_pred": st.column_config.NumberColumn("Tổng dự báo", format="%.2f"),
            "y_true": st.column_config.NumberColumn("Tổng thực tế", format="%d"),
            "series_count": st.column_config.NumberColumn("Số chuỗi", format="%d"),
            "rmse": st.column_config.NumberColumn("RMSE", format="%.4f"),
        })


def streaming_view(args: argparse.Namespace) -> None:
    configured_version = "v2"
    if args.streaming_benchmark is not None:
        try:
            configured_version = stream_csv_version(args.streaming_benchmark)
        except INPUT_ERRORS:
            pass  # Report the error below if this source is selected.
    with st.sidebar:
        version = st.selectbox("Phiên bản Streaming", ("v2", "v1"), index=int(configured_version == "v1"),
                               format_func=str.upper)
        st.button("Làm mới dữ liệu", help="Đọc lại file của lượt Replay hiện tại.")
    suffix = "_v2" if version == "v2" else ""
    benchmark_path = ROOT / "streaming" / f"streaming_benchmark{suffix}.csv"
    forecast_dir = None
    if args.streaming_benchmark is not None and configured_version == version:
        benchmark_path = args.streaming_benchmark
        forecast_dir = args.streaming_forecasts
    elif args.streaming_benchmark is None and args.streaming_forecasts is not None:
        st.warning("Cần cấu hình cả CSV và thư mục Parquet của cùng lượt để đọc dự báo.")

    streaming_results(args, version, benchmark_path, forecast_dir)


def live_streaming_view(args: argparse.Namespace) -> None:
    run = args.live_run
    st.caption(f"Live · Lượt {run.name} · Tự làm mới mỗi {args.live_refresh_seconds} giây.")
    streaming_results(args, "v2", run / "streaming_benchmark_v2.csv", run / "forecasts", live=True)


def streaming_results(args, version, benchmark_path, forecast_dir, *, live=False):
    st.subheader(f"Streaming benchmark · {version.upper()}")
    try:
        batches = read_stream_benchmark(benchmark_path, expected_version=version)
    except INPUT_ERRORS as error:
        if live and isinstance(error, FileNotFoundError):
            st.info("Đang chờ CSV benchmark của lượt Live.")
        else:
            invalid("CSV Streaming benchmark", error)
        return
    mode = "Live" if live else "Replay"
    st.caption(f"Nguồn: {benchmark_path.name} · Model {batches['model'].iat[0]} · {mode}")
    if live:
        ready = completed_stream_batches(forecast_dir, batches, live=True)
        pending = int(batches["has_forecast"].sum()) - len(ready)
        batches = batches.loc[~batches["has_forecast"] | batches["batch_id"].isin(ready)]
        if pending:
            st.info(f"Đang chờ Parquet hoàn chỉnh và khớp benchmark cho {pending} micro-batch dự báo.")
        if batches.empty:
            return
        latest_id = batches["batch_id"].max()
        now = datetime.now(timezone.utc)
        st.caption(f"Batch hoàn chỉnh gần nhất #{latest_id} · Kiểm tra lúc {now:%H:%M:%S} UTC")
    forecast_batches = batches.loc[batches["has_forecast"]]
    warmup = len(batches) - len(forecast_batches)
    batch_scope = f"{len(batches)} micro-batch · {warmup} warmup · {len(forecast_batches)} có dự báo"
    if version == "v2":
        skipped = display(batches["rows_skipped_no_history"].sum(), 0)
        batch_scope += f" · Horizon 28 ngày · {skipped} dòng thiếu lịch sử"
    st.caption(batch_scope)
    if not forecast_batches.empty:
        latest = forecast_batches.iloc[-1]
        with st.container(key="benchmark-kpis"):
            one, two, three = st.columns(3, gap="small")
            one.metric("Thông lượng batch dự báo cuối", f'{display(latest["throughput_rows_per_s"], 1)} dòng/s')
            two.metric("Latency p50 batch cuối", f'{display(latest["latency_p50_ms"], 1)} ms')
            three.metric("Latency p95 batch cuối", f'{display(latest["latency_p95_ms"], 1)} ms')
        st.caption(f'Batch #{int(latest["batch_id"])} · {latest["ts_utc"]:%d/%m/%Y %H:%M:%S} UTC')
    else:
        st.info("Các batch đã nhận là warmup. Đang chờ latency dự báo.")

    batch_ids = batches["batch_id"].tolist()
    step = max(1, (len(batch_ids) + 6) // 7)
    ticks = sorted(set(batch_ids[::step] + [batch_ids[-1]]))
    batch_axis = alt.X("batch_id:O", title="Micro-batch", axis=alt.Axis(labelAngle=0, values=ticks))
    latency_axis = alt.X("batch_id:Q", title="Micro-batch",
                         axis=alt.Axis(format="d", tickCount=6, tickMinStep=1),
                         scale=alt.Scale(zero=False, nice=False))
    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True, key="chart-throughput"):
        st.markdown("#### Throughput theo batch")
        chart(alt.Chart(batches).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
            x=batch_axis, y=alt.Y("throughput_rows_per_s:Q", title="Dòng/giây"),
            color=alt.Color("phase:N", title=None, scale=alt.Scale(
                domain=["warmup", STREAM_PHASE[version]], range=[WARMUP_SLATE, ACTUAL_BLUE])),
            tooltip=["batch_id:O", "phase:N", "rows_in:Q", "rows_scored:Q", "throughput_rows_per_s:Q"],
        ))
        st.caption("Dòng nhận vào chia cho thời gian xử lý batch, gồm ghi Parquet ở batch có dự báo.")
    with right, st.container(border=True, key="chart-latency"):
        st.markdown("#### Latency p50 / p95")
        if not forecast_batches.empty:
            points = forecast_batches.melt(
                "batch_id", value_vars=["latency_p50_ms", "latency_p95_ms"],
                var_name="percentile", value_name="ms",
            )
            points["percentile"] = points["percentile"].map({"latency_p50_ms": "p50", "latency_p95_ms": "p95"})
            chart(alt.Chart(points).mark_line(point=alt.OverlayMarkDef(size=30), strokeWidth=2.7).encode(
                x=latency_axis, y=alt.Y("ms:Q", title="Độ trễ (ms)", scale=alt.Scale(zero=True)),
                color=alt.Color("percentile:N", title=None, scale=alt.Scale(
                    domain=["p50", "p95"], range=[ACTUAL_BLUE, FORECAST_ORANGE])),
                strokeDash=alt.StrokeDash("percentile:N", title=None, scale=alt.Scale(
                    domain=["p50", "p95"], range=[[1, 0], [7, 4]])),
                tooltip=["batch_id:O", "percentile:N", alt.Tooltip("ms:Q", format=".1f")],
            ))
        horizon = "ngày d+28" if version == "v2" else "ngày d"
        st.caption(f"Từ dấu thời gian producer ngày d đến sau suy luận cho {horizon}. "
                   "Percentile theo từng batch dự báo, đo trước khi ghi Parquet. Warmup chưa có latency dự báo.")

    if live:
        if ready:
            streaming_forecast_view(args, version, ready, len(forecast_batches), live=True)
    elif version == "v2" and args.streaming_forecast_csv is not None:
        try:
            rows = read_stream_forecast_csv(args.streaming_forecast_csv, batches)
        except INPUT_ERRORS as error:
            invalid("CSV dự báo Streaming v2", error)
        else:
            verification = ("Đối chiếu thành công theo batch_id"
                            if "batch_id" in rows else "Đã đối chiếu tổng số dòng và latency tối đa. CSV thiếu batch_id")
            st.caption(f"{display(len(rows), 0)} dự báo · {verification}.")
            if rows["store_id"].eq("CA_1").all():
                first, last = rows["target_date"].agg(["min", "max"])
                st.caption(f"Chỉ cửa hàng CA_1 · Ngày đích {first:%d/%m} – {last:%d/%m/%Y} · Replay dữ liệu lịch sử")
            streaming_forecast_view(args, version, {}, len(forecast_batches), csv_rows=rows)
            if "y_true" in rows and rows["store_id"].eq("CA_1").any():
                ca1_replay_view(rows, args.streaming_forecast_csv)
    else:
        ready = completed_stream_batches(forecast_dir, batches)
        streaming_forecast_view(args, version, ready, len(forecast_batches))
    with st.expander("Số liệu micro-batch gốc"):
        st.dataframe(batches, hide_index=True, width="stretch", column_order=[
            "batch_id", "phase", "rows_in", "rows_scored", "throughput_rows_per_s",
            "latency_p50_ms", "latency_p95_ms", "latency_max_ms", "elapsed_s", "ts_utc",
            "model", "rows_skipped_no_history", "version", "has_forecast",
        ], column_config={
            "batch_id": st.column_config.NumberColumn("Batch", format="%d"),
            "phase": "Pha", "rows_in": "Dòng vào", "rows_scored": "Dòng dự báo",
            "latency_p50_ms": st.column_config.NumberColumn("p50 (ms)", format="%.1f"),
            "latency_p95_ms": st.column_config.NumberColumn("p95 (ms)", format="%.1f"),
            "throughput_rows_per_s": st.column_config.NumberColumn("Thông lượng (dòng/s)", format="%.1f"),
            "ts_utc": st.column_config.DatetimeColumn("Thời gian (UTC)", format="DD/MM/YYYY HH:mm:ss"),
        })



def evidence_view(args: argparse.Namespace) -> None:
    if args.wrmsse_checks is not None:
        st.subheader("WRMSSE Cross-validation")
        try:
            checks = read_json(args.wrmsse_checks)
            passed, failed = int(checks["score_pass_count"]), int(checks["score_fail_count"])
            with st.container(key="wrmsse-kpis"):
                one, two = st.columns(2, gap="small")
                one.metric("So sánh Python/R đạt", f"{passed}/{passed + failed}")
                two.metric("Sai khác tuyệt đối lớn nhất", f'{checks["max_abs_delta"]["abs_delta"]:.3e}')
            st.caption(f"Nguồn: {args.wrmsse_checks.name} · kiểm chứng evaluator trên cùng forecast.")
        except INPUT_ERRORS as error:
            invalid("báo cáo WRMSSE", error)

    left, right = st.columns([1.65, 1], gap="medium")
    with left, st.container(border=True, key="chart-models"):
        st.subheader("Model Comparison")
        try:
            results = pd.read_csv(args.baseline / "baseline_results.csv", usecols=[
                "model", "window", "scope", "series_count", "wrmsse", "rmse", "mae",
            ])
            fold = st.selectbox("Cửa sổ so sánh", list(FOLDS), format_func=FOLDS.get)
            selected = results.loc[results["window"].eq(fold) & results["scope"].eq("full"),
                                   ["model", "series_count", "wrmsse", "rmse", "mae"]].copy()
            selected["model"] = selected["model"].replace(MODELS)
            st.dataframe(selected, hide_index=True, width="stretch", column_config={
                "model": "Mô hình", "series_count": "Số chuỗi",
                "wrmsse": st.column_config.NumberColumn("WRMSSE", format="%.6f"),
                "rmse": st.column_config.NumberColumn("RMSE", format="%.6f"),
                "mae": st.column_config.NumberColumn("MAE", format="%.6f"),
            })
            st.caption("Nguồn: baseline_results.csv · Seasonal Naive và ETS trong cùng cửa sổ holdout.")
        except INPUT_ERRORS as error:
            invalid("CSV kết quả Baseline", error)

    with right, st.container(border=True, key="chart-etl"):
        st.subheader("Batch ETL Performance")
        try:
            etl = pd.read_csv(args.etl_benchmark, usecols=["cores", "elapsed_seconds"])
            if etl.empty or etl.isna().any().any() or (etl["elapsed_seconds"] <= 0).any():
                raise DataError("CSV ETL thiếu thời gian thực thi hợp lệ.")
            st.dataframe(etl, hide_index=True, width="stretch", column_config={
                "cores": "Core",
                "elapsed_seconds": st.column_config.NumberColumn("Thời gian (giây)", format="%.2f"),
            })
            st.caption(f"Nguồn: {args.etl_benchmark.name}. Các lượt trên máy khác nhau được trình bày theo thời gian đo.")
        except INPUT_ERRORS as error:
            invalid("CSV Batch ETL", error)


def main() -> None:
    st.set_page_config(page_title="Dự báo nhu cầu M5", layout="wide", initial_sidebar_state="auto")
    st.html(Path(__file__).with_name("style.css"))
    args = arguments()
    live = False
    with st.sidebar:
        st.html("""
            <div class="m5-brand">
              <span class="m5-brand-mark">M5</span>
              <div><strong>Demand Forecasting</strong><small>IE212 · Dashboard thực nghiệm</small></div>
            </div>
        """)
        view = st.radio("Chế độ xem", ["Dự báo", "Streaming", "Kiểm chứng"], key="view-nav", width="stretch")
        if view == "Streaming":
            live = st.radio("Chế độ Streaming", ["Replay", "Live"], index=int(args.live_run is not None),
                            horizontal=True, key="mode-nav", width="stretch") == "Live"
    title, context = {
        "Dự báo": ("Dự báo nhu cầu M5", "BATCH FORECAST"),
        "Streaming": ("Dự báo Streaming", "KAFKA & SPARK STRUCTURED STREAMING"),
        "Kiểm chứng": ("Kiểm chứng kết quả", "ĐỐI CHIẾU & HIỆU NĂNG"),
    }[view]
    badge = ""
    if view == "Streaming":
        mode, label = ("live", "Live · Streaming v2") if live else ("replay", "Replay · Dữ liệu đã lưu")
        badge = f'<span class="m5-mode m5-mode--{mode}">{label}</span>'
    st.html(f"""
        <header class="m5-masthead">
          <div><p class="m5-context">{context}</p><h1>{title}</h1></div>
          {badge}
        </header>
    """)
    if view == "Dự báo":
        forecast_view(args)
    elif view == "Streaming":
        if not live:
            streaming_view(args)
        elif args.live_run is None:
            st.info("Cấu hình --live-run theo README để đọc output Streaming v2.")
        else:
            st.fragment(run_every=args.live_refresh_seconds)(live_streaming_view)(args)
    else:
        evidence_view(args)


if __name__ == "__main__":
    main()
