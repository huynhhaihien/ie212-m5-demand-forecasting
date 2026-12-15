"""
Doi chieu streaming mo hinh 2 voi tinh offline (batch) tren cung chuoi, cung ngay du bao.
Batch: dung sales_train_evaluation.csv, cung ham table1_s28.feats43, cung mo hinh.
Chay sau khi streaming xong: python streaming/parity_check_v2.py
"""
import glob, os, sys
import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import table1_s28 as T
from scorer_v2 import build_context

DATA_DIR = os.getenv("DATA_DIR", "/data/m5")
OUT_DIR = os.getenv("OUT_DIR", "/work/parquet/streaming_forecasts_v2")
MODEL_PATH = os.getenv("MODEL_PATH", "/home/jovyan/project/models/lightgbm_43s28.txt")
OUT_CSV = os.getenv("PARITY_CSV", "/home/jovyan/project/streaming/parity_check_v2_100_samples.csv")


def main():
    files = sorted(glob.glob(os.path.join(OUT_DIR, "batch_*.parquet")))
    if not files:
        raise SystemExit(f"[ERROR] Khong co batch_*.parquet trong {OUT_DIR}")
    s = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    dup = s.duplicated(["store_id", "item_id", "target_date"]).sum()
    stores = sorted(s.store_id.unique())
    ctx = build_context(DATA_DIR, stores)
    sales = pd.read_csv(os.path.join(DATA_DIR, "sales_train_evaluation.csv"))
    sales = sales[sales.store_id.isin(stores)].reset_index(drop=True)
    assert (sales.id.to_numpy() == ctx["meta"].id.to_numpy()).all()
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    hist = np.asfortranarray(sales[day_cols].to_numpy(dtype="float32"))   # luu theo cot nhu luc train
    booster = lgb.Booster(model_file=MODEL_PATH)
    row_of = {k: i for i, k in enumerate(zip(ctx["meta"].store_id, ctx["meta"].item_id))}

    feat_diff, pred_diff, n = np.zeros(len(T.FEATS)), 0.0, 0
    actual, pred = [], []
    for tgt, part in s.groupby("target_date"):
        t = ctx["day_index"][tgt]
        r = np.array([row_of[k] for k in zip(part.store_id, part.item_id)])
        X = T.feats43(ctx, hist, t, ctx["disc"])[r]
        p = np.clip(booster.predict(X), 0, None)
        feat_diff = np.maximum(feat_diff, np.nanmax(np.abs(X - part[T.FEATS].to_numpy()), 0))
        pred_diff = max(pred_diff, float(np.abs(p - part.y_pred.to_numpy()).max()))
        n += len(part)
        if t < hist.shape[1]:
            actual.append(hist[r, t]); pred.append(part.y_pred.to_numpy())
    print(f"[INFO] {n:,} du bao streaming, trung lap {dup}, cua hang {stores}")
    print(f"[INFO] so ngay du bao: {s.target_date.nunique()} ({s.target_date.min()} -> {s.target_date.max()})")
    worst = pd.Series(feat_diff, index=T.FEATS).sort_values(ascending=False)
    print(f"[PARITY] lech dac trung lon nhat: {worst.iloc[0]:.3e} ({worst.index[0]})")
    print(f"[PARITY] lech du bao lon nhat: {pred_diff:.3e}")
    print("[PARITY] " + ("KHOP" if worst.iloc[0] < 1e-4 and pred_diff < 1e-6 else "KHONG KHOP"))
    if actual:
        a, p = np.concatenate(actual), np.concatenate(pred)
        print(f"[INFO] RMSE du bao streaming so voi thuc te ({len(a):,} dong): {np.sqrt(np.mean((a - p) ** 2)):.4f}")
    cols = ["id", "date", "target_date", "y_pred", "latency_ms", "sales_lag_28", "mean_140_s28", "promo_after_7"]
    s[[c for c in cols if c in s]].head(100).to_csv(OUT_CSV, index=False)
    print(f"[DONE] 100 dong mau: {OUT_CSV}")


if __name__ == "__main__":
    main()
