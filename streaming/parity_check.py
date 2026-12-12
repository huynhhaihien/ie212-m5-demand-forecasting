import os
import glob
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

FEATURE_COLS = [
    "store_idx", "dept_idx", "cat_idx", "state_idx",
    "wday", "month", "day_of_month", "week_of_year",
    "has_event", "snap_active",
    "sell_price", "price_change_7",
    "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28",
]

STORE_MAP = {v: i for i, v in enumerate(["CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3"])}
DEPT_MAP = {v: i for i, v in enumerate(["FOODS_1", "FOODS_2", "FOODS_3", "HOBBIES_1", "HOBBIES_2", "HOUSEHOLD_1", "HOUSEHOLD_2"])}
CAT_MAP = {v: i for i, v in enumerate(["FOODS", "HOBBIES", "HOUSEHOLD"])}
STATE_MAP = {v: i for i, v in enumerate(["CA", "TX", "WI"])}

def main():
    stream_files = sorted(glob.glob("/work/parquet/streaming_forecasts/batch_*.parquet"))
    if not stream_files:
        raise SystemExit("[ERROR] Không tìm thấy file batch_*.parquet trong /work/parquet/streaming_forecasts")

    stream_df = pd.concat([pq.read_table(f).to_pandas() for f in stream_files], ignore_index=True)
    stream_df["date_str"] = pd.to_datetime(stream_df["date"]).dt.strftime("%Y-%m-%d")

    stores = stream_df["store_id"].unique().tolist()
    batch_dfs = []
    for st in stores:
        tbl = pq.read_table(f"/work/parquet/m5_features/store_id={st}")
        bdf = tbl.to_pandas()
        bdf["store_id"] = st
        bdf["store_idx"] = STORE_MAP[st]
        bdf["dept_idx"] = bdf["dept_id"].map(DEPT_MAP)
        bdf["cat_idx"] = bdf["cat_id"].map(CAT_MAP)
        bdf["state_idx"] = bdf["state_id"].map(STATE_MAP)
        bdf["date_str"] = pd.to_datetime(bdf["date"]).dt.strftime("%Y-%m-%d")
        bdf = bdf[bdf["date_str"].isin(stream_df["date_str"].unique())].copy()
        batch_dfs.append(bdf)

    batch_df = pd.concat(batch_dfs, ignore_index=True)

    merged = pd.merge(
        stream_df,
        batch_df,
        on=["id", "date_str"],
        suffixes=("_stream", "_batch"),
        how="inner",
    )

    if merged.empty:
        raise SystemExit("[ERROR] Không khớp được bản ghi nào giữa Streaming và Batch.")

    print(f"[INFO] Matched {len(merged):,} records between Streaming and Batch.")
    max_diffs = {}
    for col in FEATURE_COLS:
        diff = np.abs(merged[f"{col}_stream"].astype(float) - merged[f"{col}_batch"].astype(float)).max()
        max_diffs[col] = float(diff)
        print(f"  - {col:18s}: max_abs_diff = {diff:.6e}")

    # Lấy 100 dòng mẫu đầu tiên xuất ra CSV làm bằng chứng bàn giao
    sample_cols = ["id", "store_id_stream", "date_str", "sales_stream", "y_pred"]
    for c in ["lag_7", "lag_14", "lag_28", "rolling_mean_7", "rolling_mean_28", "price_change_7"]:
        sample_cols.extend([f"{c}_stream", f"{c}_batch"])

    out_csv = "/home/jovyan/project/streaming/parity_check_100_samples.csv"
    merged[sample_cols].head(100).to_csv(out_csv, index=False)
    print(f"[DONE] Saved 100-row parity check table to {out_csv}")

if __name__ == "__main__":
    main()