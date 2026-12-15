"""
Buoc 9 tren MO HINH 2: LightGBM + dac trung Bang I lui 28 ngay (khong LSTM), tham so Bang III, 400 cay.
Khung giong het models/update_strategies.py: 5 moc walk-forward (27/3, 3/4, 10/4, 17/4, 24/4),
co dinh / huan luyen lai / tang dan, tan suat tuan (4 lan) va thang (1 lan), cham tren cung 5 moc.
Khac ban cu:
  - dac trung va tham so cua hybrid43_s28 (mo hinh 2); so cay goc 400 (chon tren validation o ban C)
  - du bao KHONG de quy: dac trung doanh so chi dung ngay <= t-28 <= moc
  - k = so cay x (so dong du lieu moi / so dong da hoc): tuan 400 x 2,33% = 9, thang 400 x 9,32% = 37;
    hai muc phu gap ~3,3 va ~8,3 lan nhu thiet ke cu: tuan 9/30/75, thang 37/123/308
Chay: python update_strategies_v2.py <thu_muc_du_lieu> <thu_muc_ket_qua> [seed ...]
"""
import gc, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hybrid as H
import hybrid43_s28 as F

BASE_TREES = int(os.environ.get("V2_BASE_TREES", 400))
STEP = 7
N_ORIGINS = 5
UPDATES = {"weekly": [1, 2, 3, 4], "monthly": [4]}
K_VALUES = {"weekly": [9, 30, 75], "monthly": [37, 123, 308]}   # so dau tien la k chinh
EXPECTED_FIRST = 0.5489          # ban C, seed 42: val WRMSSE cua lightgbm_43s28 voi 400 cay
EXPECTED_LAST_RETRAIN = 0.6217   # ban C, seed 42: test WRMSSE sau khi train lai toi 24/4
TOLERANCE = 0.001


def main(data_dir, out_root, seeds):
    if os.environ.get("V2_K"):     # chi dung khi chay thu tren du lieu gia
        global K_VALUES
        K_VALUES = {"weekly": [int(os.environ["V2_K"])], "monthly": [int(os.environ["V2_K"])]}
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] seeds={seeds} goc={BASE_TREES} cay k={K_VALUES} n_jobs={F.PARAMS['n_jobs']}", flush=True)

    D = F.build(data_dir)
    sales, dates = D["sales"], D["dates"]
    disc = F.discount_flags(D)
    windows = H.folds(D["days"], dates)
    val_o, test_o = windows["validation"][0], windows["test"][0]
    origins = [val_o + STEP * i for i in range(N_ORIGINS)]
    assert origins[-1] == test_o, "Moc cuoi phai trung cua so test"
    cutoffs = [str(dates[o - 1].date()) for o in origins]
    print(f"[INFO] Cac moc: {cutoffs}", flush=True)

    first = int(np.searchsorted(dates.values, np.datetime64(H.START_DATE)))
    series, t = np.nonzero(~np.isnan(D["price"][:, first:test_o]))
    t = t + first
    order = np.argsort(t, kind="stable")
    series, t = series[order].astype("int32"), t[order].astype("int32")
    del order
    rows = (int(np.searchsorted(t, val_o)), len(t))
    print(f"[INFO] so dong train/retrain: {rows}", flush=True)
    if H.EXPECT_ROWS and rows != H.EXPECT_ROWS:
        raise SystemExit(f"[FAIL] so dong khac repo {H.EXPECT_ROWS}, dung lai")

    X = np.empty((len(t), len(F.FEATS)), dtype="float32")
    y = sales[series, t].astype("float32")
    hist = sales.astype("float32")
    start = time.time()
    for day in range(first, test_o):
        lo, hi = np.searchsorted(t, [day, day + 1])
        X[lo:hi] = F.feats43(D, hist, day, disc)[series[lo:hi]]
    print(f"[INFO] xong dac trung ({time.time()-start:.0f}s)", flush=True)

    # Du bao tai moc o: chi dua doanh so truoc moc (cot < o) vao, nen khong the dung so tuong lai
    future = []
    for o in origins:
        known = sales[:, :o].astype("float32")
        future.append([F.feats43(D, known, o + h, disc) for h in range(H.HORIZON)])
    evaluators = []
    for o in origins:
        w = H.dollar_weights(D["meta"], sales[:, :o], D["days"][:o], D["calendar"], D["prices"])
        evaluators.append(H.M5Evaluator(D["meta"], sales[:, :o], dates[:o], dates[o:o + H.HORIZON], w))
    bounds = [int(np.searchsorted(t, o)) for o in origins]   # dong cua ngay < o
    probe = future[0][0]

    for seed in seeds:
        params = dict(F.PARAMS, seed=seed)
        out_csv = out_root / f"update_results_v2_seed{seed}.csv"
        print(f"\n===== SEED {seed} =====", flush=True)

        def train(lo_row, hi_row, rounds, init=None):
            start = time.perf_counter()
            data = lgb.Dataset(X[lo_row:hi_row], label=y[lo_row:hi_row], feature_name=F.FEATS,
                               categorical_feature=F.CATS, free_raw_data=init is None)
            if init is None:
                data.construct()   # giong ban C, de 400 cay dau trung voi mo hinh da cham
            model = lgb.train(params, data, num_boost_round=rounds, init_model=init)
            seconds = time.perf_counter() - start
            print(f"[TRAIN] {hi_row - lo_row:,} dong, +{rounds} cay, {seconds:.1f}s", flush=True)
            return {"model": model, "seconds": seconds, "rows": hi_row - lo_row, "scores": {}}

        def score(entry, i):
            if i not in entry["scores"]:
                o = origins[i]
                start = time.perf_counter()
                pred = np.stack([np.clip(entry["model"].predict(x), 0, None) for x in future[i]], 1)
                seconds = time.perf_counter() - start
                result = evaluators[i].evaluate(sales[:, o:o + H.HORIZON], pred)[0]
                entry["scores"][i] = {**result, "predict_time_sec": round(seconds, 2)}
            return entry["scores"][i]

        def check(label, got, expected):
            if seed != 42:
                print(f"[INFO] {label}: WRMSSE {got:.4f} (seed {seed}, khong doi chieu)", flush=True)
            elif abs(got - expected) > TOLERANCE:
                print(f"[CANH BAO] {label}: WRMSSE {got:.4f}, ban C ra {expected:.4f}. "
                      f"Van chay tiep; bao lai truoc khi dung so.", flush=True)
            else:
                print(f"[OK] {label}: WRMSSE {got:.4f} khop ban C {expected:.4f}", flush=True)

        rows_out = []

        def record(strategy, frequency, k, i, entry, updated_to, updated):
            s = score(entry, i)
            rows_out.append({
                "model": "v2_table1_s28", "seed": seed, "strategy": strategy, "frequency": frequency,
                "k": k, "cutoff": cutoffs[i], "model_updated_to": cutoffs[updated_to],
                "n_trees": entry["model"].num_trees(), "updated": int(updated),
                "train_rows": entry["rows"] if updated else 0,
                "update_time_sec": round(entry["seconds"], 2) if updated else 0.0,
                **{n: s[n] for n in ("rmse", "mae", "rmsse", "wrmsse", "predict_time_sec")}})
            pd.DataFrame(rows_out).to_csv(out_csv, index=False)
            print(f"[RESULT] {strategy}/{frequency}/k={k} moc {cutoffs[i]}: WRMSSE {s['wrmsse']:.4f}", flush=True)

        def simulate(strategy, frequency, k, make_update):
            current, updated_to = base, 0
            for i in range(N_ORIGINS):
                updated = i in UPDATES.get(frequency, [])
                if updated:
                    current = make_update(current, updated_to, i)
                    updated_to = i
                record(strategy, frequency, k, i, current, updated_to, updated)

        base = train(0, bounds[0], BASE_TREES)
        check("Moc dau (val)", score(base, 0)["wrmsse"], EXPECTED_FIRST)
        retrained = {4: train(0, bounds[4], BASE_TREES)}
        check("Huan luyen lai moc cuoi (test)", score(retrained[4], 4)["wrmsse"], EXPECTED_LAST_RETRAIN)

        def retrain(current, previous, i):
            if i not in retrained:
                retrained[i] = train(0, bounds[i], BASE_TREES)
            return retrained[i]

        simulate("fixed", "none", 0, None)
        for frequency in UPDATES:
            simulate("retrain", frequency, 0, retrain)
        for frequency, ks in K_VALUES.items():
            for k in ks:
                def incremental(current, previous, i, k=k):
                    old = current["model"]
                    new = train(bounds[previous], bounds[i], k, init=old)
                    # that su noi tiep mo hinh cu: them dung k cay, cac cay cu giu nguyen
                    assert new["model"].num_trees() == old.num_trees() + k
                    assert np.allclose(new["model"].predict(probe, num_iteration=old.num_trees()),
                                       old.predict(probe, num_iteration=old.num_trees()))
                    return new
                simulate("incremental", frequency, k, incremental)

        result = pd.DataFrame(rows_out)
        summary = result.groupby(["strategy", "frequency", "k"], as_index=False).agg(
            mean_wrmsse=("wrmsse", "mean"), mean_rmse=("rmse", "mean"),
            n_updates=("updated", "sum"), total_update_time_sec=("update_time_sec", "sum"))
        summary.to_csv(out_root / f"update_summary_v2_seed{seed}.csv", index=False)
        print(summary.to_string(index=False), flush=True)
        del base, retrained
        gc.collect()
    print(f"[DONE] Ket qua o {out_root}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3:]] or [42, 1, 2])
