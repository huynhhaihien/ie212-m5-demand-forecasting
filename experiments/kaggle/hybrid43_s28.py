"""
Buoc 9B, baseline #43 day du tren M5 (ban C): moi dac trung doanh so va cua so LSTM KET THUC TAI t-28,
nen du bao 28 ngay khong dua so du bao vao lai (chan doan 15/12: vong de quy lam sai so tu khuech dai).
Ten cot Sales_1..15 cua bai thanh sales_lag_28..42; thong ke va dem ngay tinh tren cua so ket thuc tai t-28.
Co giam gia dung gia (biet truoc) nen khong lui.

Ban goc: gan bai #43 (Weng et al.) hon: bo dac trung theo Bang I cua bai, tham so LightGBM theo Bang III,
LSTM nhan them co giam gia. So LightGBM don va LightGBM + LSTM, cung bo dac trung moi.

Bang I tren M5:
  Sales_1..15                     doanh so 1..15 ngay truoc                       (giong bai)
  Diff_mean/Mean/Median/Min/Max/Std tren 3,7,14,30,60,140 ngay                    (giong bai)
  has_sales_days / last_ / first_has_sales_day tren 7,14,30,60,140 ngay           (giong bai; tinh theo ngay)
  Promo_1..15, has_promo_days_(7..140), Promo_after_(3,7,14), Promo_(14,60,140)   (PROXY: co giam gia)
  Chi tiet: bang, cua hang, nganh, nhom hang, thang                               (khong co hang de hong, cum)
Them cho M5 (bai khong co): thu trong tuan, su kien, SNAP, gia ngay t, thay doi gia 7 ngay.
Co giam gia ngay d = gia tuan cua d thap hon gia cao nhat cua chinh san pham o cua hang do trong 4 tuan truoc
(nguong 4 tuan tu chon). Giam gia tuong lai dung gia M5 cho san cua cac tuan du bao, khong dung doanh so tuong lai.
Promo_after_k = so ngay giam gia tu ngay t den t+k-1; Promo_k = so ngay giam gia tu t-k+1 den t
(bai khong dinh nghia ro, nhom tu chon).
Khac bai: M5/WRMSSE, du bao 28 ngay de quy (bai 16), khong Kalman, objective tweedie cua do an
(bai chi ghi metric L2), bagging_freq 1 (bai khong ghi), batch va so epoch theo gioi han GPU nhu hybrid.py,
moi ngay la mot mau (bai lay mau moi 16 ngay).
"""
import gc, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hybrid as H
from hybrid import (build, net_features, DEVICE, HORIZON, START_DATE, WINDOW, N_NET,
                    dollar_weights, folds, M5Evaluator)

SEED = 42
MAX_ROUNDS = int(os.environ.get("H43_MAX_ROUNDS", 1500))
ROUND_STEP = int(os.environ.get("H43_ROUND_STEP", 100))
PARAMS = {"objective": "tweedie", "tweedie_variance_power": 1.1, "metric": "l2",
          "learning_rate": 0.02, "num_leaves": 80, "min_data_in_leaf": 200,
          "feature_fraction": 0.8, "bagging_fraction": 0.7, "bagging_freq": 1,
          "n_jobs": os.cpu_count(), "seed": SEED, "verbose": -1}
STAT_W = (3, 7, 14, 30, 60, 140)
DAY_W = (7, 14, 30, 60, 140)
PROMO_AFTER = (3, 7, 14)
PROMO_W = (14, 60, 140)
DISC_WEEKS = 4
SHIFT = 28                     # dac trung doanh so chi dung ngay <= t - SHIFT

FEATS = ([f"sales_lag_{SHIFT - 1 + d}" for d in range(1, 16)]
         + [f"{s}_{w}_s{SHIFT}" for s in ("diff_mean", "mean", "median", "min", "max", "std") for w in STAT_W]
         + [f"{s}_{w}_s{SHIFT}" for s in ("has_sales_days", "last_sale_ago", "first_sale_ago") for w in DAY_W]
         + [f"promo_{d}" for d in range(1, 16)]
         + [f"has_promo_days_{w}" for w in DAY_W]
         + [f"promo_after_{k}" for k in PROMO_AFTER]
         + [f"promo_{k}d" for k in PROMO_W]
         + ["store", "dept", "cat", "state", "month", "wday", "event", "snap", "price", "price_chg_7"])
CATS = ["store", "dept", "cat", "state", "wday"]
NET_COLS = [f"lstm_{i}" for i in range(N_NET)]


def discount_flags(D):
    """Co giam gia (so chuoi x so ngay cua lich, gom ca ngay tuong lai co gia)."""
    cal = D["calendar"].sort_values("date")
    weeks, pos = np.unique(cal.wm_yr_wk.to_numpy(), return_inverse=True)
    table = D["prices"].pivot_table(index=["store_id", "item_id"], columns="wm_yr_wk",
                                    values="sell_price", observed=True)
    keys = pd.MultiIndex.from_arrays([D["meta"].store_id, D["meta"].item_id])
    pw = table.reindex(index=keys, columns=weeks).to_numpy(dtype="float32")
    prev = np.full_like(pw, np.nan)
    for k in range(1, DISC_WEEKS + 1):
        prev[:, k:] = np.fmax(prev[:, k:], pw[:, :-k])
    with np.errstate(invalid="ignore"):
        disc_w = (pw < prev - 1e-4).astype("float32")
    disc = disc_w[:, pos]
    return disc


def window_stats(X):
    """X: (n, w) doanh so cua w ngay lien truoc ngay dich."""
    w = X.shape[1]
    pos = X > 0
    any_sale = pos.any(1)
    last = np.where(any_sale, w - 1 - np.argmax(pos[:, ::-1], 1), -1)
    first = np.where(any_sale, np.argmax(pos, 1), -1)
    return pos.sum(1), np.where(any_sale, w - last, w), np.where(any_sale, w - first, w)


def feats43(D, hist, t, disc):
    """Dac trung cua ngay t cho moi chuoi; hist[:, :t] la lich su (that hoac du bao)."""
    n = hist.shape[0]
    out = np.empty((n, len(FEATS)), dtype="float32")
    j = 0

    def put(v):
        nonlocal j
        out[:, j] = v
        j += 1

    e = t - SHIFT + 1                  # doanh so chi lay tu cot < e, tuc ngay <= t - SHIFT
    for d in range(1, 16):
        put(hist[:, e - d])
    stats = {}
    for w in STAT_W:
        X = hist[:, e - w:e]
        stats[w] = ((X[:, -1] - X[:, 0]) / (w - 1), X.mean(1), np.median(X, 1), X.min(1), X.max(1), X.std(1))
    for i in range(6):
        for w in STAT_W:
            put(stats[w][i])
    days = {w: window_stats(hist[:, e - w:e]) for w in DAY_W}
    for i in range(3):
        for w in DAY_W:
            put(days[w][i])
    for d in range(1, 16):
        put(disc[:, t - d])
    for w in DAY_W:
        put(disc[:, t - w:t].sum(1))
    for k in PROMO_AFTER:
        put(disc[:, t:t + k].sum(1))
    for k in PROMO_W:
        put(disc[:, t - k + 1:t + 1].sum(1))
    for col in range(4):
        put(D["static"][:, col])
    put(D["month"][t])
    put(D["wday"][t])
    put(D["event"][t])
    put(D["snap"][D["snap_of"], t])
    price = D["price"][:, t]
    put(price)
    put(np.nan_to_num(price - D["price"][:, t - 7]))
    assert j == len(FEATS)
    return out


class Net43(H.Net):
    """Nhu hybrid.Net (Hinh 9), dau vao moi ngay co them co giam gia (11 thay 10)."""
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(11, 512, batch_first=True)


class Windows43(H.Windows):
    def __init__(self, D, disc):
        super().__init__(D)
        self.disc = torch.tensor(disc, device=DEVICE)

    def make(self, log_sales, rows, series, t):
        t = t - (SHIFT - 1)                # cua so 16 ngay ket thuc tai t - SHIFT
        idx = t[:, None] + torch.arange(-WINDOW, 0, device=DEVICE)
        return torch.cat([super().make(log_sales, rows, series, t),
                          self.disc[series[:, None], idx][..., None]], 2)


def main(data_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] thiet bi: {DEVICE}, so GPU: {torch.cuda.device_count()}", flush=True)
    print(f"[INFO] {len(FEATS)} dac trung bang, LightGBM {PARAMS}", flush=True)
    D = build(data_dir)
    sales, dates = D["sales"], D["dates"]
    disc = discount_flags(D)
    assert disc.shape[1] >= sales.shape[1] + PROMO_AFTER[-1], "thieu gia cho Promo_after"
    windows = folds(D["days"], dates)
    val_o, test_o = windows["validation"][0], windows["test"][0]
    first = int(np.searchsorted(dates.values, np.datetime64(START_DATE)))
    assert first >= max(STAT_W) + SHIFT + 1

    series, t = np.nonzero(~np.isnan(D["price"][:, first:test_o]))
    t = t + first
    order = np.argsort(t, kind="stable")
    series, t = series[order].astype("int32"), t[order].astype("int32")
    del order
    n_train = int(np.searchsorted(t, val_o))
    rows = (n_train, len(t))
    print(f"[INFO] so dong train/retrain: {rows}", flush=True)
    if H.EXPECT_ROWS and rows != H.EXPECT_ROWS:
        raise SystemExit(f"[FAIL] so dong khac repo {H.EXPECT_ROWS}, dung lai")
    print(f"[INFO] ti le ngay giam gia (co gia, tu {START_DATE}): {disc[series, t].mean():.3%}", flush=True)

    base = len(FEATS)
    M = np.empty((len(t), base + N_NET), dtype="float32")
    y = sales[series, t].astype("float32")
    hist = sales.astype("float32")
    start = time.time()
    for day in range(first, test_o):
        lo, hi = np.searchsorted(t, [day, day + 1])
        M[lo:hi, :base] = feats43(D, hist, day, disc)[series[lo:hi]]
    print(f"[INFO] xong dac trung bang ({time.time()-start:.0f}s)", flush=True)

    # LSTM: dung lai vong huan luyen cua hybrid.py, chi doi mang va cua so dau vao
    H.Net = Net43
    W = Windows43(D, disc)
    log_sales = torch.tensor(np.log1p(sales).astype("float32"), device=DEVICE)
    start = time.time()
    while True:
        oom = False
        try:
            net = H.train_lstm(D, W, log_sales, series[:n_train], t[:n_train], out_dir / "lstm43s28_ckpt.pt")
            break
        except torch.cuda.OutOfMemoryError:
            oom = True
        if oom:
            gc.collect()
            torch.cuda.empty_cache()
            H.BATCH //= 2
            print(f"[INFO] het RAM GPU, giam batch con {H.BATCH} (ghi vao bao cao)", flush=True)
    lstm_sec = time.time() - start
    print(f"[INFO] batch LSTM dung: {H.BATCH}", flush=True)
    torch.save(net.state_dict(), out_dir / "lstm43s28.pt")
    for i in range(0, len(t), 1_000_000):
        M[i:i+1_000_000, base:] = net_features(net, W, log_sales, series[i:i+1_000_000], t[i:i+1_000_000])
    print("[INFO] xong dac trung LSTM", flush=True)

    evals = {}
    for name, o in (("val", val_o), ("test", test_o)):
        weights = dollar_weights(D["meta"], sales[:, :o], D["days"][:o], D["calendar"], D["prices"])
        evals[name] = M5Evaluator(D["meta"], sales[:, :o], dates[:o], dates[o:o+HORIZON], weights)
    ids, n = np.arange(len(D["meta"])), len(D["meta"])

    def forecast(model, use_net, origin, trees):
        buf = np.zeros((n, origin + HORIZON), dtype="float32")
        buf[:, :origin] = sales[:, :origin]
        for h in range(HORIZON):
            day = origin + h
            x = feats43(D, buf, day, disc)
            if use_net:
                lb = torch.tensor(np.log1p(buf), device=DEVICE)
                x = np.hstack([x, net_features(net, W, lb, ids, np.full(n, day))])
            buf[:, day] = np.clip(model.predict(x, num_iteration=trees), 0, None)
        return buf[:, origin:]

    results = []
    for label, use_net in (("lightgbm_43s28", False), ("lightgbm+lstm_43s28", True)):
        data_x = M if use_net else np.ascontiguousarray(M[:, :base])
        names = FEATS + (NET_COLS if use_net else [])

        def fit(count, rounds):
            d = lgb.Dataset(data_x[:count], label=y[:count], feature_name=names, categorical_feature=CATS)
            d.construct()
            began = time.time()
            m = lgb.train(PARAMS, d, num_boost_round=rounds)
            print(f"[INFO] {label}: train {count} dong, {rounds} cay, {time.time()-began:.0f}s", flush=True)
            return m

        start = time.time()
        model = fit(n_train, MAX_ROUNDS)
        scores = {}
        for trees in range(ROUND_STEP, MAX_ROUNDS + 1, ROUND_STEP):
            pred = forecast(model, use_net, val_o, trees)
            scores[trees] = float(np.sqrt(np.mean((sales[:, val_o:val_o+HORIZON] - pred) ** 2)))
            print(f"[VAL] {label} trees={trees} RMSE={scores[trees]:.4f}", flush=True)
        best = min(scores, key=scores.get)
        if best == MAX_ROUNDS:
            print(f"[WARN] {label}: so cay tot nhat cham tran {MAX_ROUNDS}", flush=True)
        pred = forecast(model, use_net, val_o, best)
        val = evals["val"].evaluate(sales[:, val_o:val_o+HORIZON], pred)[0]
        bias = 100 * (pred.sum() / sales[:, val_o:val_o+HORIZON].sum() - 1)
        print(f"[KET QUA VAL] {label}: trees={best} WRMSSE={val['wrmsse']:.4f} lech tong={bias:+.2f}%", flush=True)
        gain = pd.Series(model.feature_importance("gain"), index=names)
        gain.sort_values(ascending=False).to_csv(out_dir / f"{label}_gain.csv", header=["gain"])
        if use_net:
            print(f"[QUAN TRONG] dac trung LSTM chiem {gain[NET_COLS].sum() / gain.sum():.1%} gain", flush=True)
        del model
        gc.collect()

        model = fit(len(t), best)
        model.save_model(str(out_dir / f"{label}.txt"))
        began = time.time()
        pred = forecast(model, use_net, test_o, best)
        predict_sec = time.time() - began
        test = evals["test"].evaluate(sales[:, test_o:test_o+HORIZON], pred)[0]
        results.append({"model": label, "n_features": len(names), "best_iteration": best,
                        "val_rmse": val["rmse"], "val_wrmsse": val["wrmsse"], "val_bias_pct": bias,
                        **{f"test_{k}": test[k] for k in ("rmse", "mae", "rmsse", "wrmsse")},
                        "lstm_train_sec": round(lstm_sec, 1) if use_net else 0,
                        "lstm_batch": H.BATCH if use_net else 0,
                        "predict_sec": round(predict_sec, 1),
                        "total_sec": round(time.time() - start, 1), "device": DEVICE})
        pd.DataFrame(results).to_csv(out_dir / "hybrid43s28_results.csv", index=False)
        print(f"[KET QUA TEST] {label}: WRMSSE={test['wrmsse']:.4f}", flush=True)
        del data_x, model
        gc.collect()
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
