"""
Chan doan validation WRMSSE 1.1271 cua LightGBM + LSTM (Buoc 9B). Chi dung cua so validation.
1) Tai lap: train lai hai LightGBM tren du lieu truoc 28/3 nhu hybrid.py, phai ra 0.5775 va 1.1271.
2) Do lech: tong du bao so voi tong thuc te tung ngay.
3) Dong gop WRMSSE theo 12 cap.
4) Cung mo hinh, doi dau vao: (a) de quy binh thuong, (b) LSTM nhin doanh so that, bang van de quy,
   (c) tat ca nhin doanh so that. (b), (c) nhin truoc dap an, CHI de tim nguyen nhan.
"""
import os, sys, time
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hybrid as H
from hybrid import (build, tab_features, Windows, Net, net_features, history_features, FEATURE_COLS,
                    CATEGORICAL_COLS, NET_COLS, PARAMS, HORIZON, DEVICE, START_DATE, MAX_ROUNDS,
                    dollar_weights, folds, M5Evaluator)

EXPECT_VAL = {"lightgbm": 0.5775, "lightgbm+lstm": 1.1271}
TREES = {"lightgbm": 275, "lightgbm+lstm": 400}


def main(data_dir, lstm_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    D = build(data_dir)
    sales, dates = D["sales"], D["dates"]
    val_o = folds(D["days"], dates)["validation"][0]
    first = int(np.searchsorted(dates.values, np.datetime64(START_DATE)))
    series, t = np.nonzero(~np.isnan(D["price"][:, first:val_o]))
    t = t + first
    order = np.argsort(t, kind="stable")
    series, t = series[order].astype("int32"), t[order].astype("int32")
    print(f"[INFO] so dong train: {len(t)} (mong doi {H.EXPECT_ROWS[0] if H.EXPECT_ROWS else '-'})", flush=True)
    if H.EXPECT_ROWS and len(t) != H.EXPECT_ROWS[0]:
        raise SystemExit("[FAIL] so dong khac lan chay truoc")

    base = len(FEATURE_COLS)
    M = np.empty((len(t), base + len(NET_COLS)), dtype="float32")
    y = sales[series, t].astype("float32")
    for day in range(first, val_o):
        lo, hi = np.searchsorted(t, [day, day + 1])
        M[lo:hi, :base] = tab_features(D, day, history_features(sales[:, :day]))[series[lo:hi]]
    W = Windows(D)
    net = Net().to(DEVICE)
    net.load_state_dict(torch.load(lstm_path, map_location=DEVICE))
    net.eval()
    log_sales = torch.tensor(np.log1p(sales).astype("float32"), device=DEVICE)
    for i in range(0, len(t), 1_000_000):
        M[i:i+1_000_000, base:] = net_features(net, W, log_sales, series[i:i+1_000_000], t[i:i+1_000_000])
    print("[INFO] xong dac trung", flush=True)

    weights = dollar_weights(D["meta"], sales[:, :val_o], D["days"][:val_o], D["calendar"], D["prices"])
    ev = M5Evaluator(D["meta"], sales[:, :val_o], dates[:val_o], dates[val_o:val_o+HORIZON], weights)
    actual = sales[:, val_o:val_o+HORIZON].astype(float)
    real = sales[:, :val_o+HORIZON].astype("float64")
    log_real = torch.tensor(np.log1p(real).astype("float32"), device=DEVICE)
    ids, n = np.arange(len(D["meta"])), len(D["meta"])

    def forecast(model, use_net, trees, real_tab, real_lstm):
        buf = np.zeros_like(real)
        buf[:, :val_o] = real[:, :val_o]
        for h in range(HORIZON):
            day = val_o + h
            x = tab_features(D, day, history_features((real if real_tab else buf)[:, :day]))
            if use_net:
                src = log_real if real_lstm else torch.tensor(np.log1p(buf).astype("float32"), device=DEVICE)
                x = np.hstack([x, net_features(net, W, src, ids, np.full(n, day))])
            buf[:, day] = np.clip(model.predict(x, num_iteration=trees), 0, None)
        return buf[:, val_o:]

    rows, levels, totals = [], {}, {"thuc_te": actual.sum(0)}
    for label, use_net in (("lightgbm", False), ("lightgbm+lstm", True)):
        cols = FEATURE_COLS + (NET_COLS if use_net else [])
        X = M if use_net else np.ascontiguousarray(M[:, :base])
        d = lgb.Dataset(X, label=y, feature_name=cols, categorical_feature=CATEGORICAL_COLS)
        d.construct()
        start = time.time()
        model = lgb.train(PARAMS, d, num_boost_round=MAX_ROUNDS)
        print(f"[INFO] train {label}: {time.time()-start:.0f}s", flush=True)
        del d, X
        if use_net:
            gain = model.feature_importance("gain")
            share = gain[base:].sum() / gain.sum()
            print(f"[QUAN TRONG] {label}: dac trung LSTM chiem {share:.1%} tong gain", flush=True)
            top = pd.Series(gain, index=cols).sort_values(ascending=False).head(10)
            print(top.round(0).to_string(), flush=True)
        variants = [("de_quy", False, False)]
        if use_net:
            variants.append(("lstm_nhin_that", False, True))
        variants.append(("tat_ca_nhin_that", True, True))
        for name, rt, rl in variants:
            pred = forecast(model, use_net, TREES[label], rt, rl)
            res, _, lv = ev.evaluate(actual, pred)
            key = f"{label}|{name}"
            rows.append({"mo_hinh": label, "dau_vao": name, "wrmsse": res["wrmsse"], "rmse": res["rmse"],
                         "lech_tong_%": 100 * (pred.sum() / actual.sum() - 1)})
            levels[key] = lv.set_index("level").wrmsse_contribution
            totals[key] = pred.sum(0)
            print(f"[KQ] {key}: WRMSSE={res['wrmsse']:.4f} RMSE={res['rmse']:.4f} "
                  f"lech tong={rows[-1]['lech_tong_%']:+.2f}%", flush=True)
            if name == "de_quy":
                ok = abs(res["wrmsse"] - EXPECT_VAL[label]) < 0.002
                print(f"[TAI LAP] {label}: {res['wrmsse']:.4f} so voi {EXPECT_VAL[label]} -> "
                      f"{'KHOP' if ok else 'KHONG KHOP'}", flush=True)

    pd.set_option("display.width", 200)
    summary = pd.DataFrame(rows)
    lv = pd.DataFrame(levels)
    tot = pd.DataFrame(totals, index=dates[val_o:val_o+HORIZON].strftime("%m-%d")).round(0)
    summary.to_csv(f"{out_dir}/diag_summary.csv", index=False)
    lv.to_csv(f"{out_dir}/diag_levels.csv")
    tot.to_csv(f"{out_dir}/diag_daily_totals.csv")
    print("\n=== TOM TAT ===\n" + summary.round(4).to_string(index=False))
    print("\n=== DONG GOP WRMSSE THEO CAP (1 = tong ca nuoc, 12 = tung san pham x cua hang) ===\n"
          + lv.round(4).to_string())
    print("\n=== TONG DOANH SO TUNG NGAY ===\n" + tot.to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
