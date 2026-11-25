import os
import sys
import time
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

def build_spark(app_name: str = "M5-Feature-Engineering") -> SparkSession:
    return (
        SparkSession.builder
        .master("local[2]")
        .appName(app_name)
        .config("spark.driver.memory", "1500m")
        .config("spark.memory.fraction", "0.6")
        .config("spark.sql.shuffle.partitions", "32")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .getOrCreate()
    )

def compute_features(df: DataFrame) -> DataFrame:
    """
    Ham tao dac trung chuan (dung chung cho huan luyen va doi chieu Streaming).
    Quy tac bat buoc: moi dac trung tre/cuon deu dich lui ve truoc, KHONG ro ri ngay du bao.
    """
    # Cua so sap xep theo tung chuoi san pham tai moi cua hang theo thoi gian
    w_item = Window.partitionBy("store_id", "item_id").orderBy("date")

    # 1. Dac trung lich & su kien
    df_feat = (
        df
        .withColumn("day_of_month", F.dayofmonth("date"))
        .withColumn("week_of_year", F.weekofyear("date"))
        .withColumn("has_event", F.when(F.col("event_name_1").isNotNull(), 1).otherwise(0))
        .withColumn(
            "snap_active",
            F.when(F.col("state_id") == "CA", F.col("snap_CA"))
             .when(F.col("state_id") == "TX", F.col("snap_TX"))
             .otherwise(F.col("snap_WI"))
        )
    )

    # 2. Dac trung gia ban (danh dau gia thieu & chenh lech gia so voi 7 ngay truoc)
    df_feat = (
        df_feat
        .withColumn("is_price_missing", F.when(F.col("sell_price").isNull(), 1).otherwise(0))
        .withColumn("price_lag_7", F.lag("sell_price", 7).over(w_item))
        .withColumn(
            "price_change_7",
            F.when(
                F.col("sell_price").isNotNull() & F.col("price_lag_7").isNotNull(),
                F.col("sell_price") - F.col("price_lag_7")
            ).otherwise(0.0)
        )
        .drop("price_lag_7")
    )

    # 3. Dac trung tre (Lag 7, 14, 28 ngay)
    df_feat = (
        df_feat
        .withColumn("lag_7", F.lag("sales", 7).over(w_item))
        .withColumn("lag_14", F.lag("sales", 14).over(w_item))
        .withColumn("lag_28", F.lag("sales", 28).over(w_item))
    )

    # 4. Dac trung cuon (Rolling mean 7 va 28 ngay) - DICH LUI 1 NGAY (rowsBetween -7..-1)
    w_roll_7 = w_item.rowsBetween(-7, -1)
    w_roll_28 = w_item.rowsBetween(-28, -1)

    df_feat = (
        df_feat
        .withColumn("rolling_mean_7", F.avg("sales").over(w_roll_7))
        .withColumn("rolling_mean_28", F.avg("sales").over(w_roll_28))
    )

    # Loai bo 28 ngay dau tien cua moi chuoi (do chua du lich su de tinh lag_28)
    # va loai bo cac dong chua co gia ban (san pham chua tung ban tai thoi diem do)
    df_clean = df_feat.filter(
        F.col("lag_28").isNotNull() & F.col("sell_price").isNotNull()
    )

    return df_clean

def main(mode: str = "sample", min_date: str = "2015-01-01"):
    """
    mode = 'sample': chay thu nghiem nhanh tren 1 cua hang CA_1
    mode = 'all': chay cuon chieu tren toan bo 10 cua hang (loc tu min_date de nhe RAM)
    """
    start_time = time.time()
    spark = build_spark(f"M5-Features-{mode}")
    spark.sparkContext.setLogLevel("WARN")

    input_dir = "/work/parquet/m5_sales_long"
    output_dir = "/work/parquet/m5_features"

    if mode == "sample":
        stores = ["CA_1"]
    else:
        stores = [
            "CA_1", "CA_2", "CA_3", "CA_4",
            "TX_1", "TX_2", "TX_3",
            "WI_1", "WI_2", "WI_3"
        ]

    # Luu y: can lay du lieu som hon min_date it nhat 28 ngay de tinh du lag_28 cho ngay dau tien
    buffer_date = "2014-11-15" if min_date == "2015-01-01" else "2011-01-01"

    for idx, store in enumerate(stores):
        print(f"[INFO] Building features for store {store} ({idx + 1}/{len(stores)})...")
        df_store = (
            spark.read.parquet(input_dir)
            .filter((F.col("store_id") == store) & (F.col("date") >= F.lit(buffer_date)))
        )

        df_feat = compute_features(df_store).filter(F.col("date") >= F.lit(min_date))

        write_mode = "overwrite" if idx == 0 else "append"
        (
            df_feat
            .write
            .mode(write_mode)
            .partitionBy("store_id")
            .parquet(output_dir)
        )

    elapsed = round(time.time() - start_time, 2)
    print(f"[DONE] Feature engineering ({mode}) completed in {elapsed} seconds.")
    spark.stop()

if __name__ == "__main__":
    run_mode = sys.argv[1] if len(sys.argv) > 1 else "sample"
    start_dt = sys.argv[2] if len(sys.argv) > 2 else "2015-01-01"
    main(run_mode, start_dt)