"""
Spark Structured Streaming cho MO HINH 2 (LightGBM + dac trung Bang I lui 28 ngay).
Khung Kafka -> foreachBatch -> ghi Parquet + streaming_benchmark giu nhu spark_streaming.py cua Long.
Khac ban 1: ban ghi ngay d den thi du bao ngay d+28 (du bao truoc dung 28 ngay);
do tre = luc co du bao ngay d+28 - luc ban ghi ngay d vao Kafka. Khong so truc tiep voi do tre cua ban 1.

Chay (trong container spark, tu /home/jovyan/project):
  1) spark-submit streaming/spark_streaming_v2.py        (hoac python streaming/spark_streaming_v2.py)
  2) o terminal khac: python streaming/kafka_producer.py --store CA_1 --start-date 2015-11-01 \
         --end-date 2016-04-24 --topic sales_raw_v2
Can ~168 ngay lich su moi chuoi truoc ngay du bao dau tien, nen producer phai bat dau tu 1/11/2015.
"""
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import lightgbm as lgb
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scorer_v2 import Scorer, build_context
import table1_s28 as T

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "kafka:9092")
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "sales_raw_v2")
STARTING_OFFSETS = os.getenv("STARTING_OFFSETS", "earliest")
MAX_OFFSETS_PER_TRIGGER = int(os.getenv("MAX_OFFSETS_PER_TRIGGER", "50000"))
TRIGGER_SECONDS = os.getenv("TRIGGER_SECONDS", "2 seconds")
STORES = os.getenv("STORES", "CA_1").split(",")
DATA_DIR = os.getenv("DATA_DIR", "/data/m5")
FORECAST_FROM = os.getenv("FORECAST_FROM", "2016-04-25")      # ngay du bao dau tien (cua so test)
FORECAST_TO = os.getenv("FORECAST_TO", "2016-05-22")
MODEL_PATH = os.getenv("MODEL_PATH", "/home/jovyan/project/models/lightgbm_43s28.txt")
OUT_DIR = os.getenv("OUT_DIR", "/work/parquet/streaming_forecasts_v2")
CHECKPOINT_DIR = os.getenv("CHECKPOINT_DIR", "/work/checkpoints/m5_streaming_v2")
BENCHMARK_CSV = os.getenv("BENCHMARK_CSV", "/home/jovyan/project/streaming/streaming_benchmark_v2.csv")
DRIVER_MEMORY = os.getenv("DRIVER_MEMORY", "2g")

print(f"[INFO] Nap lich, gia cho {STORES} tu {DATA_DIR} ...", flush=True)
started = time.time()
booster = lgb.Booster(model_file=MODEL_PATH)
ctx = build_context(DATA_DIR, STORES)
if booster.num_feature() != len(T.FEATS):
    raise SystemExit(f"[ERROR] Mo hinh co {booster.num_feature()} dac trung, can {len(T.FEATS)} (mo hinh 2)")
scorer = Scorer(ctx, booster, FORECAST_FROM, FORECAST_TO)
print(f"[INFO] San sang: {len(ctx['meta']):,} chuoi, nap mat {time.time() - started:.1f}s", flush=True)


def log_benchmark(record):
    os.makedirs(os.path.dirname(BENCHMARK_CSV), exist_ok=True)
    pd.DataFrame([record]).to_csv(BENCHMARK_CSV, mode="a",
                                  header=not os.path.exists(BENCHMARK_CSV), index=False)


def process_micro_batch(batch_df, batch_id):
    if batch_df.isEmpty():
        return
    t_start = time.time()
    pdf = batch_df.toPandas()
    pdf = pdf[pdf["id"].notnull() & pdf["date"].notnull()]
    if pdf.empty:
        return
    rows_in = len(pdf)
    res, skipped = scorer.process(pdf)
    record = {"model": "v2_table1_s28", "batch_id": batch_id,
              "ts_utc": datetime.now(timezone.utc).isoformat(), "rows_in": rows_in,
              "rows_scored": len(res), "rows_skipped_no_history": skipped}
    if len(res):
        proc_ts = datetime.now(timezone.utc)
        res["latency_ms"] = (proc_ts - pd.to_datetime(res["ingest_ts"], utc=True)).dt.total_seconds() * 1000
        os.makedirs(OUT_DIR, exist_ok=True)
        res.drop(columns=["ingest_ts"]).to_parquet(os.path.join(OUT_DIR, f"batch_{batch_id}.parquet"), index=False)
        record.update(phase="forecast",
                      latency_p50_ms=round(float(np.percentile(res["latency_ms"], 50)), 1),
                      latency_p95_ms=round(float(np.percentile(res["latency_ms"], 95)), 1),
                      latency_max_ms=round(float(res["latency_ms"].max()), 1))
    else:
        record.update(phase="warmup", latency_p50_ms=None, latency_p95_ms=None, latency_max_ms=None)
    elapsed = time.time() - t_start
    record.update(elapsed_s=round(elapsed, 4),
                  throughput_rows_per_s=round(rows_in / elapsed, 1) if elapsed > 0 else None)
    log_benchmark(record)
    print(f"[BATCH {batch_id}] {record['phase']}: vao {rows_in:,}, du bao {len(res):,}, "
          f"thieu lich su {skipped:,}, {elapsed:.2f}s"
          + (f", p50 {record['latency_p50_ms']}ms p95 {record['latency_p95_ms']}ms" if len(res) else ""),
          flush=True)


def main():
    spark = (SparkSession.builder.appName("M5-Streaming-v2").master("local[2]")
             .config("spark.driver.memory", DRIVER_MEMORY)
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    schema = StructType([StructField(c, StringType()) for c in
                         ("id", "item_id", "store_id", "dept_id", "cat_id", "state_id", "date")]
                        + [StructField("sales", DoubleType()), StructField("wday", IntegerType()),
                           StructField("month", IntegerType()), StructField("event_name_1", StringType()),
                           StructField("snap_CA", IntegerType()), StructField("snap_TX", IntegerType()),
                           StructField("snap_WI", IntegerType()), StructField("sell_price", DoubleType()),
                           StructField("ingest_ts", StringType())])
    raw = (spark.readStream.format("kafka")
           .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
           .option("subscribe", KAFKA_TOPIC)
           .option("startingOffsets", STARTING_OFFSETS)
           .option("maxOffsetsPerTrigger", MAX_OFFSETS_PER_TRIGGER)
           .option("failOnDataLoss", "false").load())
    parsed = (raw.select(F.from_json(F.col("value").cast("string"), schema).alias("data"))
              .select("data.*").filter(F.col("id").isNotNull()))
    query = (parsed.writeStream.foreachBatch(process_micro_batch)
             .option("checkpointLocation", CHECKPOINT_DIR)
             .trigger(processingTime=TRIGGER_SECONDS).start())
    query.awaitTermination()


if __name__ == "__main__":
    main()
