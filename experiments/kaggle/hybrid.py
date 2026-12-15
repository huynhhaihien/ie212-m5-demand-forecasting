"""
Buoc 9B: cai dat lai y tuong cua Weng et al. (LSTM tao dac trung cho LightGBM) tren M5.
So LightGBM don voi LightGBM + dac trung LSTM, cung moi truong, cung du lieu.
Theo bai bao: cua so 16 ngay; LSTM(512) + Dense 256-256-128-64-32-16-1, truoc moi Dense la Dropout roi BatchNorm, PReLU
(Hinh 9); dac trung lay tu Dense(64), Dense(32), Dense(16) = 112 cot; Adam lr 0.001, batch 65536, loss RMSE (Bang II); dac trung LSTM dua vao LightGBM.
Khac bai bao (ghi vao bao cao): du lieu M5, do WRMSSE; dung 17 dac trung cua do an thay Bang I, khong lam
tron Kalman; dau vao moi ngay la log doanh so, SNAP, su kien, thu (M5 khong co khuyen mai); toi da 60 epoch
co dung som thay vi 2000; ti le dropout 0.2 tu chon vi bai khong ghi;
LightGBM giu tham so cua do an de so co/khong LSTM; LSTM chi hoc du lieu truoc 28/3/2016.
"""
import csv, gc, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
from torch import nn

sys.path.insert(0, os.environ.get("REPO_DIR", "/content/repo"))
from evaluation.data import load_sales, load_calendar, load_prices, dollar_weights, folds
from evaluation.metrics import M5Evaluator
from models.train_lgbm import (FEATURE_COLS, CATEGORICAL_COLS, HORIZON, STORE_MAP, DEPT_MAP,
                               CAT_MAP, STATE_MAP, MAX_ROUNDS, ROUND_STEP, history_features)

SEED, WINDOW, BATCH, N_NET = 42, 16, 65536, 64 + 32 + 16
MAX_EPOCHS, PATIENCE, DROPOUT = 60, 5, 0.2
START_DATE = "2015-06-01"
EXPECT_ROWS = (9_158_321, 10_012_041)      # so dong huan luyen trong lgbm_train_summary.csv
PARAMS = {"objective": "tweedie", "tweedie_variance_power": 1.1, "metric": "rmse",
          "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 50,
          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
          "n_jobs": os.cpu_count(), "seed": SEED, "verbose": -1}
NET_COLS = [f"lstm_{i}" for i in range(N_NET)]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(10, 512, batch_first=True)
        widths = [512, 256, 256, 128, 64, 32, 16]
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Dropout(DROPOUT), nn.BatchNorm1d(a), nn.Linear(a, b), nn.PReLU())
            for a, b in zip(widths, widths[1:]))
        self.head = nn.Sequential(nn.Dropout(DROPOUT), nn.BatchNorm1d(16), nn.Linear(16, 1))

    def run(self, x):
        h, taken = self.lstm(x)[0][:, -1], []
        for block in self.blocks:
            h = block(h)
            if h.shape[1] in (64, 32, 16):      # Hinh 9: Feature 3, 2, 1
                taken.append(h)
        return h, taken

    def features(self, x):
        return torch.cat(self.run(x)[1], 1)

    def forward(self, x):
        return self.head(self.run(x)[0]).squeeze(1)


def build(data_dir):
    meta, sales, days = load_sales(data_dir)
    calendar, dates = load_calendar(data_dir, days)
    prices = load_prices(data_dir)
    cal = calendar.set_index("d").loc[days]
    n, T = sales.shape
    weeks, week_pos = np.unique(cal.wm_yr_wk.to_numpy(), return_inverse=True)
    table = prices.pivot_table(index=["store_id", "item_id"], columns="wm_yr_wk",
                               values="sell_price", observed=True)
    keys = pd.MultiIndex.from_arrays([meta.store_id, meta.item_id])
    price = table.reindex(index=keys, columns=weeks).to_numpy(dtype="float32")[:, week_pos]
    state = meta.state_id.to_numpy()
    snap = np.stack([cal[f"snap_{s}"].to_numpy() for s in state_names(state)]).astype("float32")
    snap_of = np.array([state_names(state).index(s) for s in state])
    return dict(meta=meta, sales=sales, days=days, dates=dates, calendar=calendar, prices=prices,
                price=price, snap=snap, snap_of=snap_of,
                wday=cal.wday.to_numpy(), month=cal.month.to_numpy(),
                event=cal.event_name_1.notna().to_numpy().astype("float32"),
                dom=dates.day.to_numpy(), week=dates.isocalendar().week.to_numpy().astype("int16"),
                static=np.stack([meta.store_id.map(STORE_MAP), meta.dept_id.map(DEPT_MAP),
                                 meta.cat_id.map(CAT_MAP), meta.state_id.map(STATE_MAP)], 1))


def state_names(state):
    return sorted(set(state))


def tab_features(D, t, lags):
    """17 dac trung cua ngay t cho moi chuoi, dung thu tu FEATURE_COLS."""
    n = len(D["meta"])
    price, prev = D["price"][:, t], D["price"][:, t - 7]
    change = np.nan_to_num(price - prev)
    cols = [*D["static"].T, D["wday"][t], D["month"][t], D["dom"][t], D["week"][t],
            D["event"][t], D["snap"][D["snap_of"], t], price, change,
            lags["lag_7"], lags["lag_14"], lags["lag_28"],
            lags["rolling_mean_7"], lags["rolling_mean_28"]]
    out = np.empty((n, len(FEATURE_COLS)), dtype="float32")
    for j, c in enumerate(cols):
        out[:, j] = c
    return out


class Windows:
    """Cua so 28 ngay: log doanh so, snap, su kien, thu trong tuan."""
    def __init__(self, D):
        self.snap = torch.tensor(D["snap"], device=DEVICE)
        self.event = torch.tensor(D["event"], device=DEVICE)
        self.wday = torch.tensor(np.eye(7, dtype="float32")[D["wday"] - 1], device=DEVICE)
        self.snap_of = torch.tensor(D["snap_of"], device=DEVICE)

    def make(self, log_sales, rows, series, t):
        """log_sales[rows] la lich su; series la chi so chuoi; t la ngay can du bao."""
        idx = t[:, None] + torch.arange(-WINDOW, 0, device=DEVICE)
        return torch.cat([log_sales[rows[:, None], idx][..., None],
                          self.snap[self.snap_of[series][:, None], idx][..., None],
                          self.event[idx][..., None], self.wday[idx]], 2)


def train_lstm(D, W, log_sales, series, t, ckpt):
    """Dung som theo 28 ngay cuoi cua tap train (khong dung cua so validation 28/3-24/4)."""
    torch.manual_seed(SEED)
    net = Net().to(DEVICE)
    ngpu = max(1, torch.cuda.device_count())
    # 2 GPU tro len: moi buoc chia deu batch cho cac GPU; trong so van nam o net
    run_net = nn.DataParallel(net) if ngpu > 1 else net
    print(f"[LSTM] so GPU={ngpu} batch={BATCH} (moi GPU {BATCH // ngpu})", flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    series, t = torch.tensor(series, device=DEVICE), torch.tensor(t, device=DEVICE)
    hold = t >= t.max() - HORIZON + 1
    fit_s, fit_t, es_s, es_t = series[~hold], t[~hold], series[hold], t[hold]

    def rmse(s, day):
        return torch.sqrt(nn.functional.mse_loss(run_net(W.make(log_sales, s, s, day)), log_sales[s, day]))

    best, best_state, wait, done = float("inf"), None, 0, 0
    if ckpt.exists():
        c = torch.load(ckpt, map_location=DEVICE)
        net.load_state_dict(c["net"])
        opt.load_state_dict(c["opt"])
        best, best_state, wait, done = c["best"], c["best_state"], c["wait"], c["epoch"]
        print(f"[LSTM] tiep tuc tu epoch {done} da luu", flush=True)
    for epoch in range(done, MAX_EPOCHS):
        if wait >= PATIENCE:
            break
        run_net.train()
        total, count, start = 0.0, 0, time.time()
        for b in torch.randperm(len(fit_t), device=DEVICE).split(BATCH):
            if len(b) < 2 * ngpu:                     # BatchNorm can it nhat 2 mau
                continue
            loss = rmse(fit_s[b], fit_t[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
            count += len(b)
        run_net.eval()
        with torch.no_grad():
            se = sum(rmse(s, day).item() ** 2 * len(day)
                     for s, day in zip(es_s.split(16384), es_t.split(16384)))
        score = (se / len(es_t)) ** 0.5
        print(f"[LSTM] epoch {epoch+1}/{MAX_EPOCHS} train={total/count:.4f} giu_lai={score:.4f} "
              f"{time.time()-start:.0f}s", flush=True)
        if score < best - 1e-4:
            best, wait = score, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
        done = epoch + 1
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "best": best,
                    "best_state": best_state, "wait": wait, "epoch": done}, ckpt)
    net.load_state_dict(best_state)
    print(f"[LSTM] dung o epoch {done}, giu ban tot nhat giu_lai={best:.4f}", flush=True)
    return net.eval()


@torch.no_grad()
def net_features(net, W, log_sales, series, t):
    series, t = torch.tensor(series, device=DEVICE), torch.tensor(t, device=DEVICE)
    out = [net.features(W.make(log_sales, s, s, day)).cpu().numpy()
           for s, day in zip(series.split(16384), t.split(16384))]
    return np.concatenate(out)


def forecast(model, D, net, W, origin, trees):
    """Du bao de quy 28 ngay; chi dung doanh so that truoc origin."""
    n = len(D["meta"])
    buf = np.zeros((n, origin + HORIZON), dtype="float64")
    buf[:, :origin] = D["sales"][:, :origin]
    ids = np.arange(n)
    for h in range(HORIZON):
        t = origin + h
        x = tab_features(D, t, history_features(buf[:, :t]))
        if net is not None:
            log_buf = torch.tensor(np.log1p(buf).astype("float32"), device=DEVICE)
            x = np.hstack([x, net_features(net, W, log_buf, ids, np.full(n, t))])
        buf[:, t] = np.clip(model.predict(x, num_iteration=trees), 0, None)
    return buf[:, origin:]


def main(data_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] thiet bi: {DEVICE}")
    D = build(data_dir)
    sales, dates, n = D["sales"], D["dates"], len(D["meta"])
    windows = folds(D["days"], dates)
    val_o, test_o = windows["validation"][0], windows["test"][0]
    first = int(np.searchsorted(dates.values, np.datetime64(START_DATE)))

    # Cac dong huan luyen: ngay tu 2015-06-01, da co gia ban (giong build_features)
    series, t = np.nonzero(~np.isnan(D["price"][:, first:test_o]))
    t = t + first
    order = np.argsort(t, kind="stable")        # xep theo ngay: dong train nam lien nhau o dau
    series, t = series[order].astype("int32"), t[order].astype("int32")
    del order
    n_train = int(np.searchsorted(t, val_o))
    rows = (n_train, len(t))
    print(f"[INFO] so dong train/retrain: {rows}")
    if EXPECT_ROWS and rows != EXPECT_ROWS:
        raise SystemExit(f"[FAIL] so dong khac repo {EXPECT_ROWS}, dung lai")

    base = len(FEATURE_COLS)
    M = np.empty((len(t), base + N_NET), dtype="float32")    # khoang 5,6 GB
    y = sales[series, t].astype("float32")
    for day in range(first, test_o):
        lo, hi = np.searchsorted(t, [day, day + 1])
        M[lo:hi, :base] = tab_features(D, day, history_features(sales[:, :day]))[series[lo:hi]]
    print("[INFO] xong dac trung bang", flush=True)

    W = Windows(D)
    log_sales = torch.tensor(np.log1p(sales).astype("float32"), device=DEVICE)
    start = time.time()
    global BATCH
    while True:
        oom = False
        try:
            net = train_lstm(D, W, log_sales, series[:n_train], t[:n_train], out_dir / "lstm_v3_ckpt.pt")
            break
        except torch.cuda.OutOfMemoryError:        # GPU Colab nho hon may cua bai bao
            oom = True
        if oom:        # don bo nho NGOAI khoi except, luc nay tensor cua lan thu truoc moi duoc giai phong
            gc.collect()
            torch.cuda.empty_cache()
            BATCH //= 2
            print(f"[INFO] het RAM GPU, giam batch con {BATCH} (con trong "
                  f"{torch.cuda.mem_get_info()[0] / 1e9:.1f} GB, ghi vao bao cao)", flush=True)
    lstm_sec = time.time() - start
    torch.save(net.state_dict(), out_dir / "lstm.pt")
    for i in range(0, len(t), 1_000_000):       # ghi thang vao M, khong tao ban sao lon
        M[i:i+1_000_000, base:] = net_features(net, W, log_sales, series[i:i+1_000_000], t[i:i+1_000_000])
    print("[INFO] xong dac trung LSTM", flush=True)

    evals = {}
    for name, o in (("val", val_o), ("test", test_o)):
        weights = dollar_weights(D["meta"], sales[:, :o], D["days"][:o], D["calendar"], D["prices"])
        evals[name] = M5Evaluator(D["meta"], sales[:, :o], dates[:o], dates[o:o+HORIZON], weights)

    results = []
    for label, use_net in (("lightgbm", False), ("lightgbm+lstm", True)):
        data_x = M if use_net else np.ascontiguousarray(M[:, :base])
        names = FEATURE_COLS + (NET_COLS if use_net else [])
        active = net if use_net else None

        def fit(count, rounds):                  # count dong dau tien, khong sao chep
            d = lgb.Dataset(data_x[:count], label=y[:count], feature_name=names,
                            categorical_feature=CATEGORICAL_COLS)
            d.construct()
            return lgb.train(PARAMS, d, num_boost_round=rounds)

        start = time.time()
        model = fit(n_train, MAX_ROUNDS)
        scores = {}
        for trees in range(ROUND_STEP, MAX_ROUNDS + 1, ROUND_STEP):
            pred = forecast(model, D, active, W, val_o, trees)
            scores[trees] = float(np.sqrt(np.mean((sales[:, val_o:val_o+HORIZON] - pred) ** 2)))
            print(f"[VAL] {label} trees={trees} RMSE={scores[trees]:.4f}", flush=True)
        best = min(scores, key=scores.get)
        val = evals["val"].evaluate(sales[:, val_o:val_o+HORIZON],
                                    forecast(model, D, active, W, val_o, best))[0]
        print(f"[KET QUA VAL] {label}: trees={best} WRMSSE={val['wrmsse']:.4f}", flush=True)

        model = fit(len(t), best)
        model.save_model(str(out_dir / f"{label}.txt"))
        began = time.time()
        pred = forecast(model, D, active, W, test_o, best)
        predict_sec = time.time() - began
        test = evals["test"].evaluate(sales[:, test_o:test_o+HORIZON], pred)[0]
        results.append({"model": label, "best_iteration": best,
                        "val_rmse": val["rmse"], "val_wrmsse": val["wrmsse"],
                        **{f"test_{k}": test[k] for k in ("rmse", "mae", "rmsse", "wrmsse")},
                        "lstm_train_sec": round(lstm_sec, 1) if use_net else 0,
                        "predict_sec": round(predict_sec, 1),
                        "total_sec": round(time.time() - start, 1), "device": DEVICE})
        pd.DataFrame(results).to_csv(out_dir / "hybrid_results.csv", index=False)
        del data_x, model
        gc.collect()
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
