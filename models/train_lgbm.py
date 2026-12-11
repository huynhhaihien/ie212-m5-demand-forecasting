"""
Huan luyen LightGBM toan cuc va du bao DE QUY 28 ngay (khong ro ri du lieu).
Chay tu thu muc goc repo: python -m models.train_lgbm
"""
import os
import gc
import sys
import json
import time
import csv
import subprocess
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
import lightgbm as lgb

from evaluation.data import load_sales, load_calendar, folds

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

HORIZON = 28
MAX_ROUNDS = 400
ROUND_STEP = 25
HISTORY_FEATURES = ["lag_7", "lag_14", "lag_28", "rolling_mean_7", "rolling_mean_28"]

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

def history_features(history: np.ndarray) -> dict:
    """
    Dac trung tre/cuon cua ngay KE TIEP sau history (ma tran chuoi x ngay).
    Cung cong thuc voi features/build_features.py.
    """
    return {
        "lag_7": history[:, -7],
        "lag_14": history[:, -14],
        "lag_28": history[:, -28],
        "rolling_mean_7": history[:, -7:].mean(axis=1),
        "rolling_mean_28": history[:, -28:].mean(axis=1),
    }

def window_frames(pdf: pd.DataFrame, dates, series_ids) -> list:
    """Moi ngay du bao mot bang, dong xep dung thu tu series_ids."""
    by_date = dict(tuple(pdf[pdf["date"].isin(dates)].groupby("date")))
    frames = []
    for date in dates:
        day = by_date[date].set_index("id").reindex(series_ids)
        if day["sales"].isna().any():
            raise ValueError(f"Thieu dong dac trung ngay {date.date()}")
        frames.append(day[FEATURE_COLS].astype("float32"))
    return frames

def check_parity(frame: pd.DataFrame, history: np.ndarray):
    """Ngay du bao dau tien chi dung so that, nen phai khop voi ket qua Spark."""
    for name, values in history_features(history).items():
        if not np.allclose(frame[name].to_numpy(), values, rtol=0, atol=1e-4):
            raise ValueError(f"{name} tinh lai khong khop build_features.py")

def recursive_forecast(model, frames: list, history: np.ndarray, num_iteration: int) -> np.ndarray:
    """
    history CHI chua doanh so that truoc ngay du bao dau tien.
    Moi du bao duoc noi vao history de tinh dac trung cho ngay sau.
    Cot lag/rolling co san trong frames (tinh tu so that) bi ghi de.
    """
    n_series, n_hist = history.shape
    buf = np.empty((n_series, n_hist + len(frames)), dtype="float64")
    buf[:, :n_hist] = history
    for h, frame in enumerate(frames):
        x = frame.copy()
        for name, values in history_features(buf[:, :n_hist + h]).items():
            x[name] = values.astype("float32")
        buf[:, n_hist + h] = np.clip(model.predict(x, num_iteration=num_iteration), 0, None)
    return buf[:, n_hist:]

def rmse_of(actual, pred) -> float:
    return float(np.sqrt(np.mean((actual - pred) ** 2)))

def make_dataset(pdf: pd.DataFrame, mask) -> lgb.Dataset:
    data = lgb.Dataset(pdf.loc[mask, FEATURE_COLS], label=pdf.loc[mask, "sales"],
                       categorical_feature=CATEGORICAL_COLS, free_raw_data=True)
    data.construct()
    gc.collect()
    return data

def score(data_dir, preds_csv: Path, window: str, output_dir: Path) -> dict:
    """Cham bang script chung scripts.evaluate (RMSE, MAE, RMSSE, WRMSSE)."""
    subprocess.run([sys.executable, "-m", "scripts.evaluate", "--data-dir", str(data_dir),
                    "--predictions", str(preds_csv), "--window", window,
                    "--output-dir", str(output_dir)], check=True)
    return json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))

def write_predictions(path: Path, series_ids, dates, pred: np.ndarray):
    pd.DataFrame({
        "series_id": np.repeat(series_ids, len(dates)),
        "date": np.tile(dates.strftime("%Y-%m-%d"), len(series_ids)),
        "y_pred": pred.ravel(),
    }).to_csv(path, index=False)

def main():
    start_time = time.time()
    root = Path(__file__).resolve().parents[1]
    data_dir = Path(os.environ.get("M5_DATA_DIR", "/data/m5"))
    work_dir = Path(os.environ.get("M5_WORK_DIR", "/work"))
    feat_dir = work_dir / "parquet" / "m5_features"
    run_dir = work_dir / f"lgbm-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir.mkdir(parents=True)

    export_feature_definitions(str(root / "features" / "feature_definitions.csv"))

    metadata, sales, days = load_sales(data_dir)
    _, dates = load_calendar(data_dir, days)
    series_ids = metadata["series_id"].to_numpy()
    windows = folds(days, dates)
    val_end, val_dates = windows["validation"]    # val_end = so ngay lich su truoc validation
    test_end, test_dates = windows["test"]

    print("[INFO] Loading partitioned feature Parquet via PyArrow (no JVM)...")
    pdf = load_partitioned_features(str(feat_dir), min_train_date="2015-06-01")

    val_frames = window_frames(pdf, val_dates, series_ids)
    test_frames = window_frames(pdf, test_dates, series_ids)
    check_parity(val_frames[0], sales[:, :val_end])
    check_parity(test_frames[0], sales[:, :test_end])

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

    # 1) Chon so cay: train < validation, cham du bao DE QUY tren validation
    train_mask = pdf["date"] < val_dates[0]
    train_rows = int(train_mask.sum())
    print(f"[INFO] Stage 1: training on {train_rows:,} rows (< {val_dates[0].date()})...")
    model = lgb.train(params, make_dataset(pdf, train_mask), num_boost_round=MAX_ROUNDS)

    val_actual = sales[:, val_end:val_end + HORIZON]
    scores = {}
    for n in range(ROUND_STEP, MAX_ROUNDS + 1, ROUND_STEP):
        pred = recursive_forecast(model, val_frames, sales[:, :val_end], n)
        scores[n] = rmse_of(val_actual, pred)
        print(f"[VAL] trees={n} recursive RMSE={scores[n]:.4f}")
    best_n = min(scores, key=scores.get)
    if best_n == MAX_ROUNDS:
        print("[WARN] best_n cham MAX_ROUNDS, nen tang MAX_ROUNDS")

    val_csv = run_dir / "val_preds.csv"
    write_predictions(val_csv, series_ids, val_dates,
                      recursive_forecast(model, val_frames, sales[:, :val_end], best_n))
    del model
    gc.collect()

    # 2) Huan luyen lai den het validation voi best_n, roi du bao test
    full_mask = pdf["date"] < test_dates[0]
    full_rows = int(full_mask.sum())
    print(f"[INFO] Stage 2: retraining {best_n} trees on {full_rows:,} rows (< {test_dates[0].date()})...")
    dfull = make_dataset(pdf, full_mask)
    del pdf
    gc.collect()
    model = lgb.train(params, dfull, num_boost_round=best_n)

    model_out = root / "models" / "lgbm_model.txt"
    model.save_model(str(model_out))

    test_csv = run_dir / "test_preds.csv"
    write_predictions(test_csv, series_ids, test_dates,
                      recursive_forecast(model, test_frames, sales[:, :test_end], best_n))

    val_m = score(data_dir, val_csv, "validation", run_dir / "eval-validation")
    test_m = score(data_dir, test_csv, "test", run_dir / "eval-test")

    summary = {
        "model": "LightGBM_Tweedie_recursive",
        "train_rows": train_rows,
        "val_rows": val_actual.size,
        "retrain_rows": full_rows,
        "test_rows": len(series_ids) * HORIZON,
        "best_iteration": best_n,
        "val_rmse": round(val_m["rmse"], 4),
        "val_wrmsse": round(val_m["wrmsse"], 4),
        "test_rmse": round(test_m["rmse"], 4),
        "test_mae": round(test_m["mae"], 4),
        "test_rmsse": round(test_m["rmsse"], 4),
        "test_wrmsse": round(test_m["wrmsse"], 4),
        "train_time_sec": round(time.time() - start_time, 2),
    }
    pd.DataFrame([summary]).to_csv(root / "models" / "lgbm_train_summary.csv", index=False)
    print(f"[DONE] {summary}")
    print(f"[DONE] Predictions and metrics in {run_dir}")

if __name__ == "__main__":
    main()
