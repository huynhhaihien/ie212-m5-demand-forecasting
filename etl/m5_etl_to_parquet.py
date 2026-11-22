import csv
import os
import sys
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, DoubleType,
)

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
STATES = ["CA", "TX", "WI"]
CALENDAR_SCHEMA = StructType([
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
PRICES_SCHEMA = StructType([
    StructField("store_id", StringType(), True),
    StructField("item_id", StringType(), True),
    StructField("wm_yr_wk", IntegerType(), True),
    StructField("sell_price", DoubleType(), True),
])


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


def _read_csv(spark, path, schema):
    try:
        frame = spark.read.csv(path, header=True, schema=schema,
                               mode="FAILFAST", enforceSchema=False)
        # Force every declared field to parse before any output can be written.
        frame.agg(*[F.count(F.col(c)).alias(c) for c in frame.columns]).first()
        return frame
    except Exception as exc:
        raise ValueError(f"Invalid CSV input {path}: {exc}") from exc


def _reject(frame, condition, message, columns):
    examples = frame.where(condition).select(*columns).limit(5).collect()
    if examples:
        raise ValueError(f"{message}; examples: {[r.asDict() for r in examples]}")


def _unique(frame, keys, label):
    examples = frame.groupBy(*keys).count().where(F.col("count") > 1).limit(5).collect()
    if examples:
        raise ValueError(f"{label}: duplicate keys {keys}; examples: "
                         f"{[r.asDict() for r in examples]}")


def etl_to_parquet(spark, data_dir, output_dir, *, n_days=1941):
    """Validate the entire input and all state plans before writing Parquet.

    Production uses 1941 days. n_days permits small, isolated fixtures.
    Successful reruns replace the output; writes across states are not atomic.
    Source CSVs must remain unchanged throughout validation and writing.
    """
    if not isinstance(n_days, int) or n_days <= 0:
        raise ValueError("n_days must be a positive integer")
    day_cols = [f"d_{i}" for i in range(1, n_days + 1)]
    calendar = _read_csv(spark, f"{data_dir}/calendar.csv", CALENDAR_SCHEMA)
    prices = _read_csv(spark, f"{data_dir}/sell_prices.csv", PRICES_SCHEMA)
    # Preserve raw tokens so malformed and null sales have useful diagnostics.
    sales_schema = StructType([StructField(c, StringType(), True)
                               for c in ID_COLS + day_cols])
    sales = _read_csv(spark, f"{data_dir}/sales_train_evaluation.csv", sales_schema)

    _reject(calendar, F.col("d").isNull() | ~F.col("d").rlike(r"^d_[1-9][0-9]*$"),
            "calendar.d must be non-null and formatted as d_<positive integer>", ["d"])
    _unique(calendar, ["d"], "calendar")
    _reject(calendar, F.col("wm_yr_wk").isNull()
            | ~F.col("date").rlike(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
            | F.expr("try_cast(date as date)").isNull(),
            "calendar has a missing/invalid date or week", ["d", "date", "wm_yr_wk"])
    missing = (spark.createDataFrame([(d,) for d in day_cols], ["d"])
               .join(calendar.select("d"), on="d", how="left_anti").limit(5).collect())
    if missing:
        raise ValueError(f"calendar is missing sales days; examples: {[r.d for r in missing]}")
    calendar = calendar.withColumn("date", F.to_date(F.col("date"), "yyyy-MM-dd"))

    _reject(prices, F.col("store_id").isNull() | F.col("item_id").isNull()
            | F.col("wm_yr_wk").isNull(), "sell_prices has null join keys",
            ["store_id", "item_id", "wm_yr_wk"])
    _unique(prices, ["store_id", "item_id", "wm_yr_wk"], "sell_prices")
    invalid_metadata = F.lit(False)
    for column in ID_COLS:
        invalid_metadata = invalid_metadata | F.col(column).isNull()
    _reject(sales, invalid_metadata | ~F.col("state_id").isin(STATES),
            "sales has null metadata or an unsupported state", ID_COLS)
    _unique(sales, ["id"], "sales.id")
    counts = {r.state_id: r["count"] for r in sales.groupBy("state_id").count().collect()}
    input_rows = sum(counts.values())
    if input_rows == 0:
        raise ValueError("sales input is empty")

    stack_args = ", ".join([f"'{d}', {d}" for d in day_cols])
    raw_long = sales.select(*ID_COLS, F.expr(f"stack({n_days}, {stack_args}) as (d, _sales_raw)"))
    typed_long = raw_long.withColumn("sales", F.expr("try_cast(_sales_raw as int)"))
    _reject(typed_long, F.col("_sales_raw").isNull()
            | ~F.trim(F.col("_sales_raw")).rlike(r"^[+-]?[0-9]+$")
            | F.col("sales").isNull() | (F.col("sales") < 0),
            "sales must be a non-null, nonnegative int32 integer",
            ["id", "item_id", "store_id", "d", "_sales_raw"])
    long_sales = typed_long.drop("_sales_raw")

    prepared = []
    state_rows = {}
    for state in STATES:
        expected = counts.get(state, 0) * n_days
        state_long = long_sales.filter(F.col("state_id") == state)
        if state_long.count() != expected:
            raise ValueError(f"{state}: wide-to-long cardinality does not equal {expected}")
        state_prices = prices.filter(F.col("store_id").startswith(f"{state}_"))
        joined = (state_long.join(F.broadcast(calendar), on="d", how="left")
                  .join(state_prices, on=["store_id", "item_id", "wm_yr_wk"], how="left"))
        actual = joined.agg(F.count("*").alias("rows"),
                            F.countDistinct(F.struct("id", "d")).alias("keys")).first()
        if actual.rows != expected or actual.keys != expected:
            raise ValueError(f"{state}: join cardinality/unique (id,d) mismatch; "
                             f"expected={expected}, rows={actual.rows}, unique_keys={actual.keys}")
        prepared.append(joined)
        state_rows[state] = expected

    # No writer runs until every state has passed the preflight above.
    for idx, joined in enumerate(prepared):
        (joined.write.mode("overwrite" if idx == 0 else "append")
         .option("compression", "snappy").partitionBy("store_id").parquet(str(output_dir)))
    return {"input_rows": input_rows, "output_rows": input_rows * n_days,
            "state_rows": state_rows}


def main(cores: str = "2", *, data_dir="/data/m5",
         output_dir="/work/parquet/m5_sales_long",
         log_path="/home/jovyan/project/etl/etl_benchmark.csv", n_days=1941):
    start_time = time.time()
    spark = build_spark(cores)
    spark.sparkContext.setLogLevel("WARN")
    try:
        result = etl_to_parquet(spark, data_dir, output_dir, n_days=n_days)
        elapsed = round(time.time() - start_time, 2)
        if log_path is not None:
            file_exists = os.path.isfile(log_path)
            with open(log_path, mode="a", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                if not file_exists:
                    writer.writerow(["cores", "elapsed_seconds", "output_path"])
                writer.writerow([cores, elapsed, str(output_dir)])
        print(f"[DONE] ETL completed in {elapsed} seconds using {cores} core(s).")
        return result
    finally:
        spark.stop()


if __name__ == "__main__":
    num_cores = sys.argv[1] if len(sys.argv) > 1 else "2"
    main(num_cores)
