"""Observational EDA on raw M5. No cleaned or imputed dataset is produced."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import fingerprints, load_sales, load_calendar, load_prices, FILES

COLUMN_MEANINGS = {
    "id": "Mã chuỗi sản phẩm–cửa hàng và hậu tố bộ dữ liệu",
    "item_id": "Mã sản phẩm", "dept_id": "Bộ phận", "cat_id": "Nhóm hàng",
    "store_id": "Cửa hàng", "state_id": "Bang", "d_*": "Số đơn vị bán trong ngày d_n",
    "date": "Ngày lịch", "wm_yr_wk": "Khóa tuần bán lẻ để nối giá",
    "weekday": "Tên thứ", "wday": "Mã thứ trong tuần", "month": "Tháng",
    "year": "Năm", "d": "Khóa ngày nối doanh số",
    "event_name_1": "Sự kiện thứ nhất", "event_type_1": "Loại sự kiện thứ nhất",
    "event_name_2": "Sự kiện thứ hai", "event_type_2": "Loại sự kiện thứ hai",
    "snap_CA": "Cờ SNAP tại California", "snap_TX": "Cờ SNAP tại Texas",
    "snap_WI": "Cờ SNAP tại Wisconsin", "sell_price": "Giá bán theo sản phẩm–cửa hàng–tuần",
}


def analyze(data_dir, output_dir, limit=None):
    """limit is smoke-only. Full notebook always calls with limit=None."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise ValueError("Use a new EDA output directory to preserve previous evidence")
    before = fingerprints(data_dir)
    metadata, sales, days = load_sales(data_dir, limit)
    calendar, dates = load_calendar(data_dir, days)
    prices = load_prices(data_dir)
    output_dir.mkdir(parents=True)
    scope = "full" if limit is None else "smoke"
    aligned = calendar.set_index("d").loc[days]
    zero_counts = np.zeros(len(metadata), dtype="int64")
    daily = np.zeros(len(days), dtype="int64")
    for start in range(0, len(metadata), 1000):
        block = sales[start:start + 1000]
        zero_counts[start:start + len(block)] = (block == 0).sum(axis=1)
        daily += block.sum(axis=0, dtype="int64")
    totals = pd.DataFrame({"date": dates, "units": daily}).set_index("date")
    zero_group = (metadata[["cat_id"]].assign(zero=zero_counts, cells=len(days))
                  .groupby("cat_id", observed=True)[["zero", "cells"]].sum())
    zero_group["zero_rate"] = zero_group.zero / zero_group.cells

    # Expected item-store-week grid, restricted to observed historical days.
    # Counts are observations of missing join records, not assertions of cause.
    weekly_groups = prices.groupby("wm_yr_wk", observed=True).indices
    series_keys = pd.MultiIndex.from_frame(metadata[["store_id", "item_id"]])
    weekly = []
    missing_positive_units_days = 0
    for week in aligned.wm_yr_wk.unique():
        records = prices.iloc[weekly_groups.get(week, [])]
        lookup = records.set_index(["store_id", "item_id"])["sell_price"]
        joined = lookup.reindex(series_keys)
        missing = joined.isna().to_numpy()
        no_record = ~series_keys.isin(lookup.index)
        week_columns = aligned.wm_yr_wk.to_numpy() == week
        positive_days = np.zeros(len(metadata), dtype="int64")
        for start in range(0, len(metadata), 1000):
            block = sales[start:start + 1000, :][:, week_columns]
            positive_days[start:start + len(block)] = (block > 0).sum(axis=1)
        missing_positive_units_days += int(positive_days[missing].sum())
        weekly.append({"wm_yr_wk": int(week), "start_date": str(dates[week_columns][0].date()),
                       "expected_series_weeks": len(metadata),
                       "missing_price": int(missing.sum()), "absent_record": int(no_record.sum()),
                       "explicit_null": int((missing & ~no_record).sum()),
                       "missing_series_days": int(missing.sum() * week_columns.sum())})
    price_missing = pd.DataFrame(weekly)

    descriptions = []
    for filename in FILES:
        # Raw-column types/null counts are measured across *all* rows in chunks.
        rows = 0
        missing_by_column = None
        measured_types = {}
        for chunk in pd.read_csv(Path(data_dir) / filename, chunksize=1000):
            rows += len(chunk)
            nulls = chunk.isna().sum()
            missing_by_column = nulls if missing_by_column is None else missing_by_column + nulls
            for name, dtype in chunk.dtypes.items():
                measured_types.setdefault(name, set()).add(str(dtype))
        for column, types in measured_types.items():
            descriptions.append({"file": filename, "column": column,
                "observed_chunk_dtypes": " / ".join(sorted(types)),
                "meaning": COLUMN_MEANINGS.get("d_*" if column.startswith("d_") else column,
                                                "Chưa xác minh ý nghĩa"),
                "missing": int(missing_by_column[column]), "rows": rows})
    description = pd.DataFrame(descriptions)
    file_overview = description.groupby("file", sort=False).agg(
        rows=("rows", "first"), columns=("column", "count"))
    summary = {"scope": scope, "series": len(metadata), "days": len(days),
               "sales_columns": len(days) + len(metadata.columns),
               "start_date": str(dates[0].date()), "end_date": str(dates[-1].date()),
               "historical_cells": int(sales.size), "zero_cells": int(zero_counts.sum()),
               "zero_rate": float(zero_counts.sum() / sales.size),
               "total_units": int(daily.sum()),
               **{name: int(metadata[name].nunique()) for name in
                  ["item_id", "store_id", "state_id", "cat_id", "dept_id"]},
               "price_rows": len(prices), "price_null_rows": int(prices.sell_price.isna().sum()),
               "invalid_observed_prices": int(((prices.sell_price <= 0) |
                    (prices.sell_price.notna() & ~np.isfinite(prices.sell_price))).sum()),
               "missing_price_series_weeks": int(price_missing.missing_price.sum()),
               "missing_price_positive_sales_days": missing_positive_units_days,
               "price_weeks_not_in_calendar": int((~prices.wm_yr_wk.isin(calendar.wm_yr_wk)).sum()),
               "checks": "Sales/calendar/price keys validated; sales dates consecutive; raw inputs unchanged"}
    descriptions_path = output_dir / "column_description.csv"
    description.to_csv(descriptions_path, index=False)
    file_overview.to_csv(output_dir / "file_overview.csv")
    pd.DataFrame([summary]).to_csv(output_dir / "summary.csv", index=False)
    zero_group.to_csv(output_dir / "zero_by_category.csv")
    totals.to_csv(output_dir / "daily_sales.csv")
    price_missing.to_csv(output_dir / "missing_prices.csv", index=False)

    figures = []
    def chart(name, title, draw, ylabel):
        fig, ax = plt.subplots(figsize=(10, 4))
        draw(ax)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        fig.tight_layout()
        fig.savefig(output_dir / f"{name}.png", dpi=140)
        figures.append((name, title, fig))

    chart("01_daily", "Tổng doanh số theo ngày — dữ liệu lịch sử", lambda ax:
          totals.units.plot(ax=ax), "Đơn vị")
    weekly_data = pd.DataFrame({"week": aligned.wm_yr_wk.to_numpy(), "date": dates,
        "units": daily}).groupby("week").agg(start_date=("date", "min"),
                                              observed_days=("date", "count"), units=("units", "sum"))
    weekly_data.to_csv(output_dir / "weekly_sales.csv")
    weekly_totals = weekly_data.set_index("start_date").units
    chart("02_weekly", "Tổng doanh số theo tuần bán lẻ (tuần biên có thể chưa đủ ngày)", lambda ax:
          weekly_totals.plot(ax=ax), "Đơn vị")
    weekday = totals.groupby(totals.index.dayofweek).units.mean()
    chart("03_weekday", "Doanh số trung bình theo thứ — 0=Thứ Hai", lambda ax:
          weekday.plot.bar(ax=ax), "Đơn vị/ngày")
    seasonal = totals.assign(year=totals.index.year, month=totals.index.month).pivot_table(
        index="month", columns="year", values="units", aggfunc="mean")
    chart("04_yearly", "Mùa vụ: trung bình ngày theo tháng và năm", lambda ax:
          seasonal.plot(ax=ax), "Đơn vị/ngày")
    events = aligned[["event_name_1", "event_name_2"]].copy()
    event_frame = events.assign(units=daily).melt(id_vars="units", value_name="event").dropna(subset=["event"])
    no_event = events.isna().all(axis=1).to_numpy()
    event_frame = pd.concat([event_frame[["event", "units"]],
        pd.DataFrame({"event": "Không sự kiện", "units": daily[no_event]})], ignore_index=True)
    event_frame.groupby("event").units.agg(["count", "mean", "sum"]).to_csv(output_dir / "events.csv")
    event_means = event_frame.groupby("event").units.mean().sort_values().tail(12)
    chart("05_events", "Trung bình ngày theo sự kiện (hai cột) — không suy luận nhân quả", lambda ax:
          (event_means.plot.barh(ax=ax), ax.set_xlabel("Đơn vị/ngày")), "Sự kiện")
    chart("06_zeros", "Tỷ lệ ô doanh số bằng 0 theo nhóm hàng", lambda ax:
          zero_group.zero_rate.plot.bar(ax=ax), "Tỷ lệ")
    chart("07_prices", "Phân bố giá quan sát — không điền giá thiếu", lambda ax:
          ax.hist(prices.sell_price.dropna(), bins=60), "Số bản ghi sản phẩm–cửa hàng–tuần")
    missing_timeline = price_missing.assign(start_date=pd.to_datetime(price_missing.start_date))
    chart("08_missing_prices", "Số chuỗi thiếu giá sau nối theo tuần lịch sử", lambda ax:
          missing_timeline.set_index("start_date").missing_price.plot(ax=ax), "Số chuỗi")
    observations = [
        f"Phạm vi {scope}: {summary['series']} chuỗi, {summary['days']} ngày; không trộn smoke với full.",
        f"Khoảng lịch sử: {summary['start_date']} đến {summary['end_date']}.",
        f"Tỷ lệ doanh số 0 toàn bộ: {summary['zero_rate']:.6%}; cần xem thêm chênh lệch nhóm hàng.",
        f"Có {summary['store_id']} cửa hàng, {summary['state_id']} bang, {summary['item_id']} sản phẩm.",
        f"Nhóm có tỷ lệ 0 cao nhất: {zero_group.zero_rate.idxmax()} ({zero_group.zero_rate.max():.6%}).",
        f"Thiếu giá trên lưới chuỗi–tuần lịch sử: {summary['missing_price_series_weeks']}; chưa kết luận nguyên nhân.",
        f"Ngày có doanh số dương nhưng thiếu giá: {missing_positive_units_days}; cần xem lại trước tính trọng số.",
        "Ngày, khóa chuỗi và khóa giá được kiểm tra; không điền thiếu hoặc tạo bộ dữ liệu sạch trong EDA.",
        "Biểu đồ sự kiện là thống kê mô tả, chưa kiểm soát mùa vụ/xu hướng; không thể suy ra tác động nhân quả.",
        "Mọi bảng và hình trong lần chạy này lấy từ CSV thực; không dùng số kỳ vọng trong tài liệu làm kết quả.",
    ]
    (output_dir / "observations.md").write_text("\n".join("- " + x for x in observations), encoding="utf-8")
    import json
    if fingerprints(data_dir) != before:
        raise RuntimeError("Input fingerprints changed during EDA")
    (output_dir / "manifest.json").write_text(json.dumps(
        {"status": "PASS", "scope": scope, "inputs": before, "summary": summary},
        ensure_ascii=False, indent=2), encoding="utf-8")
    return summary, description, zero_group, price_missing, observations, figures
