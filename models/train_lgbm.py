import os
import gc
import time
import csv
from datetime import timedelta
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
import lightgbm as lgb

FEATURE_COLS = [
    "store_idx", "dept_idx", "cat_idx", "state_idx",
    "wday", "month", "day_of_month", "week_of_year",
    "has_event", "snap_active",
    "sell_price", "price_change_7",
    "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_28"
]

CATEGORICAL_COLS = ["store_idx", "dept_idx", "cat_idx", "state_idx", "wday", "month"]

FEATURE_DEFINITIONS = [
    ("store_idx", "int16", "Ma hoa so nguyen cua store_id (0..9)", "Tinh"),
    ("dept_idx", "int16", "Ma hoa so nguyen cua dept_id", "Tinh"),
    ("cat_idx", "int16", "Ma hoa so nguyen cua cat_id", "Tinh"),
    ("state_idx", "int16", "Ma hoa so nguyen cua state_id", "Tinh"),
    ("wday", "int16", "Thu trong tuan (1..7) tu calendar", "Lich"),
    ("month", "int16", "Thang trong nam (1..12) tu calendar", "Lich"),
    ("day_of_month", "int16", "Ngay trong thang (1..31) tu date", "Lich"),
    ("week_of_year", "int16", "Tuan trong nam (1..53) tu date", "Lich"),
    ("has_event", "int16", "1 neu event_name_1 khac null, nguoc lai 0", "Lich"),
    ("snap_active", "int16", "Co tro cap SNAP tuong ung bang (CA/TX/WI)", "Lich"),
    ("sell_price", "float32", "Gia ban hien tai trong tuan wm_yr_wk", "Gia"),
    ("price_change_7", "float32", "sell_price(t) - sell_price(t-7), 0 neu thieu", "Gia"),
    ("lag_7", "float32", "Doanh so sales(t-7) cua cung (store_id, item_id)", "Tre"),
    ("lag_14", "float32", "Doanh so sales(t-14) cua cung (store_id, item_id)", "Tre"),
    ("lag_28", "float32", "Doanh so sales(t-28) cua cung (store_id, item_id)", "Tre"),
    ("rolling_mean_7", "float32", "Trung binh sales tu t-7 den t-1 (dich lui 1 ngay)", "Cuon"),
    ("rolling_mean_28", "float32", "Trung binh sales tu t-28 den t-1 (dich lui 1 ngay)", "Cuon"),
]

STORES = ["CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3"]
DEPTS = ["FOODS_1", "FOODS_2", "FOODS_3", "HOBBIES_1", "HOBBIES_2", "HOUSEHOLD_1", "HOUSEHOLD_2"]
CATS = ["FOODS", "HOBBIES", "HOUSEHOLD"]
STATES = ["CA", "TX", "WI"]

STORE_MAP = {v: i for i, v in enumerate(STORES)}
DEPT_MAP = {v: i for i, v in enumerate(DEPTS)}
CAT_MAP = {v: i for i, v in enumerate(CATS)}
STATE_MAP = {v: i for i, v in enumerate(STATES)}

def export_feature_definitions(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["feature_name", "dtype", "formula_and_window", "group"])
        writer.writerows(FEATURE_DEFINITIONS)
    print(f"[INFO] Exported feature definitions to {path}")

def load_partitioned_features(feat_dir: str, min_train_date: str = "2015-06-01") -> pd.DataFrame:
    """
    Doc truc tiep tung phan vung store_id bang pyarrow, ep kieu gon nhe ngay lap tuc
    de giu muc RAM luon duoi 1GB (khong khoi dong JVM Spark).
    """
    read_cols = [
        "id", "item_id", "dept_id", "cat_id", "state_id",
        "date", "sales", "wday", "month", "day_of_month", "week_of_year",
        "has_event", "snap_active", "sell_price", "price_change_7",
        "lag_7", "lag_14", "lag_28", "rolling_mean_7", "rolling_mean_28"
    ]
    min_dt = pd.to_datetime(min_train_date)
    chunks = []

    for store in STORES:
        part_path = os.path.join(feat_dir, f"store_id={store}")
        table = pq.read_table(part_path, columns=read_cols)
        df_s = table.to_pandas()
        del table

        df_s["date"] = pd.to_datetime(df_s["date"])
        df_s = df_s[df_s["date"] >= min_dt].copy()

        df_s["store_id"] = store
        df_s["store_idx"] = np.int16(STORE_MAP[store])
        df_s["dept_idx"] = df_s["dept_id"].map(DEPT_MAP).astype("int16")
        df_s["cat_idx"] = df_s["cat_id"].map(CAT_MAP).astype("int16")
        df_s["state_idx"] = df_s["state_id"].map(STATE_MAP).astype("int16")
        df_s.drop(columns=["dept_id", "cat_id", "state_id"], inplace=True)

        for col in ["wday", "month", "day_of_month", "week_of_year", "has_event", "snap_active"]:
            df_s[col] = df_s[col].astype("int16")

        for col in ["sales", "sell_price", "price_change_7", "lag_7", "lag_14", "lag_28", "rolling_mean_7", "rolling_mean_28"]:
            df_s[col] = df_s[col].astype("float32")

        chunks.append(df_s)
        gc.collect()

    print("[INFO] Concatenating 10 stores...")
    pdf = pd.concat(chunks, ignore_index=True)
    del chunks
    gc.collect()
    return pdf

def main():
    start_time = time.time()
    feat_dir = "/work/parquet/m5_features"
    model_out = "/home/jovyan/project/models/lgbm_model.txt"
    def_out = "/home/jovyan/project/features/feature_definitions.csv"
    preds_out = "/work/parquet/lgbm_test_preds.parquet"

    export_feature_definitions(def_out)

    print("[INFO] Loading partitioned feature Parquet via PyArrow (no JVM)...")
    pdf = load_partitioned_features(feat_dir, min_train_date="2015-06-01")
    print(f"[INFO] Loaded {len(pdf):,} rows cleanly into memory.")

    max_date = pdf["date"].max()
    test_start = max_date - timedelta(days=27)
    val_start = test_start - timedelta(days=28)

    print(f"[INFO] Time split -> Train: < {val_start.date()} | Val: {val_start.date()}..{(test_start - timedelta(days=1)).date()} | Test: {test_start.date()}..{max_date.date()}")

    train_mask = pdf["date"] < val_start
    val_mask = (pdf["date"] >= val_start) & (pdf["date"] < test_start)
    test_mask = pdf["date"] >= test_start

    X_train = pdf.loc[train_mask, FEATURE_COLS]
    y_train = pdf.loc[train_mask, "sales"]
    X_val = pdf.loc[val_mask, FEATURE_COLS]
    y_val = pdf.loc[val_mask, "sales"]

    test_df = pdf.loc[test_mask, ["id", "item_id", "store_id", "date", "sales"]].copy()
    X_test = pdf.loc[test_mask, FEATURE_COLS].copy()

    del pdf
    gc.collect()

    print(f"[INFO] Shapes -> Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    dtrain = lgb.Dataset(X_train, label=y_train, categorical_feature=CATEGORICAL_COLS, free_raw_data=True)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain, categorical_feature=CATEGORICAL_COLS, free_raw_data=True)

    del X_train, y_train, X_val, y_val
    gc.collect()

    params = {
        "objective": "tweedie",
        "tweedie_variance_power": 1.1,
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 50,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "n_jobs": 2,
        "seed": 42,
        "verbose": -1
    }

    print("[INFO] Training LightGBM model...")
    model = lgb.train(
        params,
        dtrain,
        num_boost_round=400,
        valid_sets=[dtrain, dval],
        valid_names=["train", "valid"],
        callbacks=[
            lgb.early_stopping(stopping_rounds=30, verbose=True),
            lgb.log_evaluation(period=50)
        ]
    )

    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    model.save_model(model_out)
    print(f"[INFO] Saved model to {model_out}")

    test_df["y_pred"] = np.clip(model.predict(X_test, num_iteration=model.best_iteration), 0, None)

    rmse = float(np.sqrt(np.mean((test_df["sales"] - test_df["y_pred"]) ** 2)))
    mae = float(np.mean(np.abs(test_df["sales"] - test_df["y_pred"])))
    elapsed = round(time.time() - start_time, 2)

    print(f"[RESULT] Test RMSE: {rmse:.4f} | Test MAE: {mae:.4f} | Total time: {elapsed}s")

    test_df.to_parquet(preds_out, index=False)
    print(f"[DONE] Saved test predictions to {preds_out}")

if __name__ == "__main__":
    main()