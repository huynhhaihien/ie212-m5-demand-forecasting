import os
import sys
import time
import csv
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, DoubleType
)

def build_spark(cores: str = "2") -> SparkSession:
    return (
        SparkSession.builder
        .master(f"local[{cores}]")
        .appName(f"M5-ETL-Parquet-cores-{cores}")
        .config("spark.driver.memory", "1500m")
        .config("spark.memory.fraction", "0.6")
        .config("spark.sql.shuffle.partitions", "48")
        .config("spark.sql.autoBroadcastJoinThreshold", "-1")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .getOrCreate()
    )

def main(cores: str = "2"):
    start_time = time.time()
    spark = build_spark(cores)
    spark.sparkContext.setLogLevel("WARN")

    data_dir = "/data/m5"
    output_dir = "/work/parquet/m5_sales_long"
    log_path = "/home/jovyan/project/etl/etl_benchmark.csv"

    calendar_schema = StructType([
        StructField("date", StringType(), True),
        StructField("wm_yr_wk", IntegerType(), True),
        StructField("weekday", StringType(), True),
        StructField("wday", IntegerType(), True),
        StructField("month", IntegerType(), True),
        StructField("year", IntegerType(), True),
        StructField("d", StringType(), True),
        StructField("event_name_1", StringType(), True),
        StructField("event_type_1", StringType(), True),
        StructField("event_name_2", StringType(), True),
        StructField("event_type_2", StringType(), True),
        StructField("snap_CA", IntegerType(), True),
        StructField("snap_TX", IntegerType(), True),
        StructField("snap_WI", IntegerType(), True),
    ])

    prices_schema = StructType([
        StructField("store_id", StringType(), True),
        StructField("item_id", StringType(), True),
        StructField("wm_yr_wk", IntegerType(), True),
        StructField("sell_price", DoubleType(), True),
    ])

    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    day_cols = [f"d_{i}" for i in range(1, 1942)]
    sales_schema = StructType(
        [StructField(c, StringType(), True) for c in id_cols] +
        [StructField(d, IntegerType(), True) for d in day_cols]
    )

    print(f"[INFO] Reading M5 CSV files with {cores} core(s)...")
    df_cal = spark.read.csv(f"{data_dir}/calendar.csv", header=True, schema=calendar_schema)
    df_cal_clean = df_cal.withColumn("date", F.to_date(F.col("date"), "yyyy-MM-dd"))
    df_prices = spark.read.csv(f"{data_dir}/sell_prices.csv", header=True, schema=prices_schema)
    df_sales = spark.read.csv(f"{data_dir}/sales_train_evaluation.csv", header=True, schema=sales_schema)

    n_days = len(day_cols)
    stack_args = ", ".join([f"'{d}', {d}" for d in day_cols])
    stack_expr = f"stack({n_days}, {stack_args}) as (d, sales)"

    states = ["CA", "TX", "WI"]
    for idx, state in enumerate(states):
        print(f"[INFO] Processing state {state} ({idx + 1}/{len(states)})...")
        df_sales_state = df_sales.filter(F.col("state_id") == state)
        df_prices_state = df_prices.filter(F.col("store_id").startswith(f"{state}_"))

        df_long = df_sales_state.select(*id_cols, F.expr(stack_expr))
        df_joined = (
            df_long
            .join(F.broadcast(df_cal_clean), on="d", how="left")
            .join(df_prices_state, on=["store_id", "item_id", "wm_yr_wk"], how="left")
        )

        write_mode = "overwrite" if idx == 0 else "append"
        (
            df_joined
            .write
            .mode(write_mode)
            .partitionBy("store_id")
            .parquet(output_dir)
        )

    elapsed = round(time.time() - start_time, 2)
    print(f"[DONE] ETL completed in {elapsed} seconds using {cores} core(s).")

    file_exists = os.path.isfile(log_path)
    with open(log_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["cores", "elapsed_seconds", "output_path"])
        writer.writerow([cores, elapsed, output_dir])

    spark.stop()

if __name__ == "__main__":
    num_cores = sys.argv[1] if len(sys.argv) > 1 else "2"
    main(num_cores)