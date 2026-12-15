import os
import json
import time
import argparse
from datetime import datetime, timezone

import pandas as pd
import pyarrow.parquet as pq
from kafka import KafkaProducer

ALL_STORES = ["CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3"]


def parse_args():
    parser = argparse.ArgumentParser(description="M5 Daily Sales Kafka Producer")
    parser.add_argument("--bootstrap-servers", default="kafka:9092", help="Kafka broker address")
    parser.add_argument("--topic", default="sales_raw", help="Target Kafka topic")
    parser.add_argument("--store", default="CA_1", help="Store ID to replay (e.g., CA_1 or ALL)")
    parser.add_argument("--start-date", default="2016-03-28", help="Start date (includes 28d warmup)")
    parser.add_argument("--end-date", default=None, help="Optional end date (inclusive), YYYY-MM-DD")
    parser.add_argument("--day-delay", type=float, default=1.0, help="Seconds to wait between days")
    parser.add_argument("--parquet-dir", default="/work/parquet/m5_sales_long")
    return parser.parse_args()


def main():
    args = parse_args()
    stores = ALL_STORES if args.store == "ALL" else [args.store]

    errors = []  # gom lỗi gửi bất đồng bộ

    producer = KafkaProducer(
        bootstrap_servers=args.bootstrap_servers,
        key_serializer=lambda k: k.encode("utf-8"),
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        acks="all",
        linger_ms=20,
        batch_size=64 * 1024,
        compression_type="gzip",
    )

    cols = [
        "id", "item_id", "dept_id", "cat_id", "state_id",
        "date", "sales", "wday", "month",
        "event_name_1", "snap_CA", "snap_TX", "snap_WI", "sell_price",
    ]

    print(f"[INFO] Loading data for stores: {stores} from {args.start_date}...")
    dfs = []
    for st in stores:
        table = pq.read_table(os.path.join(args.parquet_dir, f"store_id={st}"), columns=cols)
        df = table.to_pandas()
        df["store_id"] = st
        df["date_str"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df = df[df["date_str"] >= args.start_date]
        if args.end_date:
            df = df[df["date_str"] <= args.end_date]
        dfs.append(df)

    full_df = pd.concat(dfs, ignore_index=True)
    if full_df.empty:
        raise SystemExit("[ERROR] Không có dữ liệu trong khoảng ngày đã chọn.")

    # Kiểm tra mỗi chuỗi có đủ số ngày (shift theo dòng ở phía Spark phụ thuộc điều này)
    days_per_series = full_df.groupby(["store_id", "item_id"])["date_str"].nunique()
    n_days = full_df["date_str"].nunique()
    if (days_per_series != n_days).any():
        print(f"[WARN] {(days_per_series != n_days).sum():,} chuỗi bị thiếu ngày -> lag có thể lệch.")

    print(f"[INFO] Ready to stream {len(full_df):,} records across {n_days} days...")
    total_sent = 0
    t0 = time.time()

    def on_error(exc):
        errors.append(exc)

    for d_str, day_df in full_df.groupby("date_str", sort=True):
        day_start = time.time()

        for row in day_df.itertuples(index=False):
            payload = {
                "id": row.id,
                "item_id": row.item_id,
                "store_id": row.store_id,
                "dept_id": row.dept_id,
                "cat_id": row.cat_id,
                "state_id": row.state_id,
                "date": row.date_str,
                "sales": float(row.sales) if pd.notnull(row.sales) else 0.0,
                "wday": int(row.wday),
                "month": int(row.month),
                "event_name_1": row.event_name_1 if pd.notnull(row.event_name_1) else None,
                "snap_CA": int(row.snap_CA),
                "snap_TX": int(row.snap_TX),
                "snap_WI": int(row.snap_WI),
                "sell_price": float(row.sell_price) if pd.notnull(row.sell_price) else None,
                "ingest_ts": datetime.now(timezone.utc).isoformat(),
            }
            producer.send(args.topic, key=f"{row.store_id}_{row.item_id}", value=payload).add_errback(on_error)
            total_sent += 1

        producer.flush()
        elapsed_day = time.time() - day_start
        print(f"[STREAMED] Date: {d_str} | Records: {len(day_df):,} | Send time: {elapsed_day:.2f}s")

        if errors:
            producer.close()
            raise SystemExit(f"[ERROR] {len(errors)} message gửi thất bại, ví dụ: {errors[0]!r}")

        if args.day_delay > 0:
            time.sleep(args.day_delay)

    total_time = time.time() - t0
    print(f"[DONE] Sent {total_sent:,} messages in {total_time:.2f}s ({total_sent / total_time:,.1f} msg/s)")
    producer.close()


if __name__ == "__main__":
    main()
