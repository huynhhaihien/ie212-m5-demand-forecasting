import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import lightgbm as lgb
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType

# ----------------------------------------------------------------------------
# Cấu hình (có thể ghi đè bằng biến môi trường)
# ----------------------------------------------------------------------------
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "kafka:9092")
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "sales_raw")
# "earliest" an toàn hơn "latest": không mất dữ liệu warmup nếu producer chạy trước.
# Lưu ý: chỉ có tác dụng khi checkpoint còn trống -> mỗi lần chạy mới hãy dùng topic/checkpoint mới.
STARTING_OFFSETS = os.getenv("STARTING_OFFSETS", "earliest")
MAX_OFFSETS_PER_TRIGGER = int(os.getenv("MAX_OFFSETS_PER_TRIGGER", "50000"))
TRIGGER_SECONDS = os.getenv("TRIGGER_SECONDS", "2 seconds")
TEST_START_DATE = os.getenv("TEST_START_DATE", "2016-04-25")  # phải khớp với producer: start-date + 28 ngày
MODEL_PATH = os.getenv("MODEL_PATH", "/home/jovyan/project/models/lgbm_model.txt")
OUT_DIR = os.getenv("OUT_DIR", "/work/parquet/streaming_forecasts")
CHECKPOINT_DIR = os.getenv("CHECKPOINT_DIR", "/work/checkpoints/m5_streaming")
BENCHMARK_CSV = os.getenv("BENCHMARK_CSV", "/home/jovyan/project/streaming/streaming_benchmark.csv")
DRIVER_MEMORY = os.getenv("DRIVER_MEMORY", "2g")
BUFFER_DAYS = 29  # 28 ngày lịch sử + ngày hiện tại

# Khớp 100% với FEATURE_COLS và CATEGORICAL_COLS trong models/train_lgbm.py
FEATURE_COLS = [
    "store_idx", "dept_idx", "cat_idx", "state_idx",
    "wday", "month", "day_of_month", "week_of_year",
    "has_event", "snap_active",
    "sell_price", "price_change_7",
    "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28",
]
# PHẢI khớp chính xác (kể cả thứ tự theo FEATURE_COLS) với CATEGORICAL_COLS trong models/train_lgbm.py
CATEGORICAL_COLS = ["store_idx", "dept_idx", "cat_idx", "state_idx", "wday", "month"]

STORE_MAP = {v: i for i, v in enumerate(["CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3"])}
DEPT_MAP = {v: i for i, v in enumerate(["FOODS_1", "FOODS_2", "FOODS_3", "HOBBIES_1", "HOBBIES_2", "HOUSEHOLD_1", "HOUSEHOLD_2"])}
CAT_MAP = {v: i for i, v in enumerate(["FOODS", "HOBBIES", "HOUSEHOLD"])}
STATE_MAP = {v: i for i, v in enumerate(["CA", "TX", "WI"])}

KEYS = ["store_id", "item_id"]
BUFFER_COLS = ["store_id", "item_id", "date_dt", "sales", "sell_price", "is_new"]

# Nạp mô hình LightGBM đã huấn luyện
booster = lgb.Booster(model_file=MODEL_PATH)

# Bộ đệm lịch sử BUFFER_DAYS ngày gần nhất cho từng chuỗi (store_id, item_id)
history_buffer = pd.DataFrame(columns=BUFFER_COLS)


def map_idx(series: pd.Series, mapping: dict) -> pd.Series:
    """Map sang chỉ số; giá trị lạ -> -1 thay vì làm crash astype."""
    return series.map(mapping).fillna(-1).astype("int16")


def compute_streaming_features(df_new: pd.DataFrame) -> pd.DataFrame:
    """Tính feature nhân quả (vectorized) cho các bản ghi mới của micro-batch."""
    global history_buffer

    df_new = df_new.copy()
    df_new["date_dt"] = pd.to_datetime(df_new["date"])
    df_new["is_new"] = True

    # Ghép lịch sử từ buffer; bản ghi mới ghi đè bản ghi trùng (keep="last")
    combined = pd.concat([history_buffer, df_new], ignore_index=True)
    combined = (
        combined.sort_values(KEYS + ["date_dt"])
        .drop_duplicates(subset=KEYS + ["date_dt"], keep="last")
        .reset_index(drop=True)
    )
    combined["is_new"] = combined["is_new"].astype(bool)

    grp = combined.groupby(KEYS, sort=False)

    # Ma trận lag 1..28 (cột k-1 = sales cách k dòng/ngày). Chỉ dùng quá khứ -> không rò rỉ.
    n = len(combined)
    lags = np.empty((n, 28), dtype=np.float64)
    sales_grp = grp["sales"]
    for k in range(1, 29):
        lags[:, k - 1] = sales_grp.shift(k).to_numpy()

    def rolling_mean(w: int) -> np.ndarray:
        # Tương đương shift(1).rolling(w, min_periods=1).mean().fillna(0)
        block = lags[:, :w]
        cnt = (~np.isnan(block)).sum(axis=1)
        tot = np.nansum(block, axis=1)
        return np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0)

    combined["lag_7"] = np.nan_to_num(lags[:, 6]).astype("float32")
    combined["lag_14"] = np.nan_to_num(lags[:, 13]).astype("float32")
    combined["lag_28"] = np.nan_to_num(lags[:, 27]).astype("float32")
    combined["rolling_mean_7"] = rolling_mean(7).astype("float32")
    combined["rolling_mean_28"] = rolling_mean(28).astype("float32")

    # Nhóm giá bán
    prev_price_7 = grp["sell_price"].shift(7)
    combined["price_change_7"] = (combined["sell_price"] - prev_price_7).fillna(0.0).astype("float32")
    combined["sell_price"] = combined["sell_price"].astype("float32")

    # Cập nhật buffer: giữ BUFFER_DAYS ngày gần nhất, đánh dấu là dữ liệu cũ
    max_dt = combined["date_dt"].max()
    history_buffer = combined.loc[
        combined["date_dt"] > (max_dt - pd.Timedelta(days=BUFFER_DAYS)), BUFFER_COLS
    ].copy()
    history_buffer["is_new"] = False

   # Chỉ giữ các bản ghi mới của micro-batch hiện tại
    out = combined[combined["is_new"]].copy()
    out["date_dt"] = pd.to_datetime(out["date_dt"])  # <--- THÊM DÒNG NÀY ĐỂ ĐẢM BẢO KIỂU DATETIME

    # Nhóm tĩnh & nhóm lịch
    out["store_idx"] = map_idx(out["store_id"], STORE_MAP)
    out["dept_idx"] = map_idx(out["dept_id"], DEPT_MAP)
    out["cat_idx"] = map_idx(out["cat_id"], CAT_MAP)
    out["state_idx"] = map_idx(out["state_id"], STATE_MAP)
    out["wday"] = out["wday"].astype("int16")
    out["month"] = out["month"].astype("int16")
    out["day_of_month"] = out["date_dt"].dt.day.astype("int16")
    out["week_of_year"] = out["date_dt"].dt.isocalendar().week.astype("int16")
    out["has_event"] = out["event_name_1"].notnull().astype("int16")
    
    out["snap_active"] = np.select(
        [out["state_id"] == "CA", out["state_id"] == "TX"],
        [out["snap_CA"], out["snap_TX"]],
        default=out["snap_WI"],
    ).astype("int16")
    return out


def prepare_model_input(df: pd.DataFrame) -> pd.DataFrame:
    """Nếu model được train với dtype 'category', ép lại đúng danh mục lúc train."""
    X = df[FEATURE_COLS].copy()
    pandas_cats = getattr(booster, "pandas_categorical", None)
    if pandas_cats:
        cat_cols = [c for c in FEATURE_COLS if c in CATEGORICAL_COLS]
        for col, cats in zip(cat_cols, pandas_cats):
            X[col] = pd.Categorical(X[col], categories=cats)
    return X


def log_benchmark(record: dict) -> None:
    """Ghi thêm 1 dòng vào streaming_benchmark.csv (tự tạo thư mục và header)."""
    os.makedirs(os.path.dirname(BENCHMARK_CSV), exist_ok=True)
    pd.DataFrame([record]).to_csv(
        BENCHMARK_CSV, mode="a", header=not os.path.exists(BENCHMARK_CSV), index=False
    )


def process_micro_batch(batch_df, batch_id):
    if batch_df.isEmpty():
        return

    t_start = time.time()
    pdf = batch_df.toPandas()
    pdf = pdf[pdf["id"].notnull() & pdf["date"].notnull()]  # bỏ message JSON hỏng
    if pdf.empty:
        return

    rows_in = len(pdf)
    feat_pdf = compute_streaming_features(pdf)

    # Chỉ xuất dự báo khi đã bước vào giai đoạn Test
    test_pdf = feat_pdf[feat_pdf["date"] >= TEST_START_DATE].copy()
    if len(test_pdf) == 0:
        elapsed = time.time() - t_start
        throughput = rows_in / elapsed if elapsed > 0 else float("nan")
        log_benchmark({
            "batch_id": batch_id, "ts_utc": datetime.now(timezone.utc).isoformat(),
            "phase": "warmup", "rows_in": rows_in, "rows_scored": 0,
            "elapsed_s": round(elapsed, 4), "throughput_rows_per_s": round(throughput, 1),
            "latency_p50_ms": None, "latency_p95_ms": None, "latency_max_ms": None,
        })
        print(f"[BATCH {batch_id}] Warmup ingested {rows_in:,} rows (dates < {TEST_START_DATE}) "
              f"| Throughput: {throughput:,.0f} rows/s")
        return

    preds = np.clip(booster.predict(prepare_model_input(test_pdf)), 0, None)
    test_pdf["y_pred"] = preds

    proc_ts = datetime.now(timezone.utc)
    test_pdf["ingest_dt"] = pd.to_datetime(test_pdf["ingest_ts"], utc=True)
    test_pdf["latency_ms"] = (proc_ts - test_pdf["ingest_dt"]).dt.total_seconds() * 1000.0

    os.makedirs(OUT_DIR, exist_ok=True)
    out_file = os.path.join(OUT_DIR, f"batch_{batch_id}.parquet")
    save_cols = ["id", "item_id", "store_id", "date", "sales", "y_pred", "latency_ms"] + FEATURE_COLS
    test_pdf[save_cols].to_parquet(out_file, index=False)

    p50 = np.percentile(test_pdf["latency_ms"], 50)
    p95 = np.percentile(test_pdf["latency_ms"], 95)
    lat_max = float(test_pdf["latency_ms"].max())

    # Thông lượng xử lý của Spark: số dòng nhận vào / thời gian xử lý trọn micro-batch
    # (toPandas + feature + predict + ghi parquet)
    elapsed = time.time() - t_start
    throughput = rows_in / elapsed if elapsed > 0 else float("nan")

    log_benchmark({
        "batch_id": batch_id, "ts_utc": proc_ts.isoformat(),
        "phase": "test", "rows_in": rows_in, "rows_scored": len(test_pdf),
        "elapsed_s": round(elapsed, 4), "throughput_rows_per_s": round(throughput, 1),
        "latency_p50_ms": round(float(p50), 1), "latency_p95_ms": round(float(p95), 1),
        "latency_max_ms": round(lat_max, 1),
    })
    print(
        f"[BATCH {batch_id}] Scored {len(test_pdf):,} rows in {elapsed:.2f}s | "
        f"Throughput: {throughput:,.0f} rows/s | "
        f"Latency p50: {p50:.1f}ms, p95: {p95:.1f}ms"
    )


def main():
    spark = (
        SparkSession.builder
        .appName("M5-Structured-Streaming")
        .master("local[2]")
        .config("spark.driver.memory", DRIVER_MEMORY)
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    schema = StructType([
        StructField("id", StringType()),
        StructField("item_id", StringType()),
        StructField("store_id", StringType()),
        StructField("dept_id", StringType()),
        StructField("cat_id", StringType()),
        StructField("state_id", StringType()),
        StructField("date", StringType()),
        StructField("sales", DoubleType()),
        StructField("wday", IntegerType()),
        StructField("month", IntegerType()),
        StructField("event_name_1", StringType()),
        StructField("snap_CA", IntegerType()),
        StructField("snap_TX", IntegerType()),
        StructField("snap_WI", IntegerType()),
        StructField("sell_price", DoubleType()),
        StructField("ingest_ts", StringType()),
    ])

    raw_stream = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
        .option("subscribe", KAFKA_TOPIC)
        .option("startingOffsets", STARTING_OFFSETS)
        .option("maxOffsetsPerTrigger", MAX_OFFSETS_PER_TRIGGER)
        .option("failOnDataLoss", "false")
        .load()
    )

    parsed_stream = (
        raw_stream
        .select(F.from_json(F.col("value").cast("string"), schema).alias("data"))
        .select("data.*")
        .filter(F.col("id").isNotNull())
    )

    query = (
        parsed_stream.writeStream
        .foreachBatch(process_micro_batch)
        .option("checkpointLocation", CHECKPOINT_DIR)
        .trigger(processingTime=TRIGGER_SECONDS)
        .start()
    )
    query.awaitTermination()


if __name__ == "__main__":
    main()
