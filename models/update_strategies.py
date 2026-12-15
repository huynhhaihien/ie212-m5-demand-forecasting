"""
Buoc 9: so sanh ba chien luoc cap nhat mo hinh bang mo phong walk-forward.
Chay tu thu muc goc repo: python -m models.update_strategies
Bien moi truong M5_DATA_DIR, M5_WORK_DIR giong train_lgbm. Khong ghi de file cu.
"""
import gc
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

from evaluation.data import load_sales, load_calendar, load_prices, dollar_weights, folds
from evaluation.metrics import M5Evaluator
from models.train_lgbm import (FEATURE_COLS, CATEGORICAL_COLS, HORIZON,
                               load_partitioned_features, window_frames,
                               check_parity, recursive_forecast)

# Giong het tham so trong train_lgbm.main()
PARAMS = {
    "objective": "tweedie", "tweedie_variance_power": 1.1, "metric": "rmse",
    "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 50,
    "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
    "n_jobs": 2, "seed": 42, "verbose": -1,
}
SEED = int(os.environ.get("M5_SEED", "42"))
PARAMS["seed"] = SEED
BASE_TREES = 125
STEP = 7
N_ORIGINS = 5                                    # 27/3, 3/4, 10/4, 17/4, 24/4
UPDATES = {"weekly": [1, 2, 3, 4], "monthly": [4]}   # chi so moc co cap nhat
K_VALUES = {"weekly": [3, 10, 25], "monthly": [12, 40, 100]}   # so dau tien la k chinh
EXPECTED_FIRST = 0.5499                          # val_wrmsse trong lgbm_train_summary.csv
EXPECTED_LAST_RETRAIN = 0.6906                   # test_wrmsse
TOLERANCE = 0.001


def check(label, got, expected):
    if expected is None or SEED != 42:           # so doi chieu chi dung cho seed 42
        print(f"[INFO] {label}: WRMSSE {got:.4f} (seed {SEED}, khong doi chieu)")
        return
    if abs(got - expected) > TOLERANCE:
        raise SystemExit(f"[FAIL] {label}: WRMSSE {got:.4f}, mong doi {expected:.4f}. Dung lai.")
    print(f"[OK] {label}: WRMSSE {got:.4f} khop {expected:.4f}")


def main():
    data_dir = Path(os.environ.get("M5_DATA_DIR", "/data/m5"))
    work_dir = Path(os.environ.get("M5_WORK_DIR", "/work"))
    out_dir = work_dir / f"update-{time.strftime('%Y%m%d-%H%M%S')}-seed{SEED}"
    out_dir.mkdir(parents=True)
    out_csv = out_dir / f"update_results_seed{SEED}.csv"

    metadata, sales, days = load_sales(data_dir)
    calendar, dates = load_calendar(data_dir, days)
    prices = load_prices(data_dir)
    series_ids = metadata["series_id"].to_numpy()
    windows = folds(days, dates)
    # origin = so ngay lich su da biet; du bao 28 ngay ke tiep
    origins = [windows["validation"][0] + STEP * i for i in range(N_ORIGINS)]
    assert origins[-1] == windows["test"][0], "Moc cuoi phai trung cua so test"
    cutoffs = [str(dates[o - 1].date()) for o in origins]
    print(f"[INFO] Cac moc: {cutoffs}")

    pdf = load_partitioned_features(str(work_dir / "parquet" / "m5_features"),
                                    min_train_date="2015-06-01")
    frames = []
    for o in origins:
        f = window_frames(pdf, dates[o:o + HORIZON], series_ids)
        check_parity(f[0], sales[:, :o])
        frames.append(f)
    # Chi giu phan can de huan luyen, cho nhe RAM
    X = pdf[FEATURE_COLS].astype("float32")
    y = pdf["sales"].to_numpy(dtype="float32")
    day = pdf["date"].to_numpy()
    del pdf
    gc.collect()

    evaluators = []
    for o in origins:
        weights = dollar_weights(metadata, sales[:, :o], days[:o], calendar, prices)
        evaluators.append(M5Evaluator(metadata, sales[:, :o], dates[:o],
                                      dates[o:o + HORIZON], weights))

    def train(first, last, rounds, init=None):
        """Hoc tren cac dong co first <= date < last (first=None: tu dau)."""
        start = time.perf_counter()
        mask = day < np.datetime64(dates[last])
        if first is not None:
            mask &= day >= np.datetime64(dates[first])
        data = lgb.Dataset(X.loc[mask], label=y[mask], categorical_feature=CATEGORICAL_COLS,
                           free_raw_data=init is None)   # init_model can giu du lieu tho
        if init is None:
            # Phai dung construct() truoc nhu train_lgbm.make_dataset: neu de lgb.train tu dung,
            # seed=42 doi cach lay mau de chia bin va mo hinh se khac.
            data.construct()
        model = lgb.train(PARAMS, data, num_boost_round=rounds, init_model=init)
        seconds = time.perf_counter() - start
        print(f"[TRAIN] {int(mask.sum()):,} dong, +{rounds} cay, {seconds:.1f}s")
        return {"model": model, "seconds": seconds, "rows": int(mask.sum()), "scores": {}}

    def score(entry, i):
        """Du bao va cham tai moc i; mo hinh giong nhau thi dung lai ket qua."""
        if i not in entry["scores"]:
            o = origins[i]
            start = time.perf_counter()
            pred = recursive_forecast(entry["model"], frames[i], sales[:, :o],
                                      entry["model"].num_trees())
            seconds = time.perf_counter() - start
            result, _, _ = evaluators[i].evaluate(sales[:, o:o + HORIZON], pred)
            entry["scores"][i] = {**result, "predict_time_sec": round(seconds, 2)}
        return entry["scores"][i]

    rows = []

    def record(strategy, frequency, k, i, entry, updated_to, updated):
        s = score(entry, i)
        rows.append({
            "seed": SEED, "strategy": strategy, "frequency": frequency, "k": k,
            "cutoff": cutoffs[i], "model_updated_to": cutoffs[updated_to],
            "n_trees": entry["model"].num_trees(), "updated": int(updated),
            "train_rows": entry["rows"] if updated else 0,
            "update_time_sec": round(entry["seconds"], 2) if updated else 0.0,
            **{name: s[name] for name in
               ("rmse", "mae", "rmsse", "wrmsse", "predict_time_sec")},
        })
        pd.DataFrame(rows).to_csv(out_csv, index=False)   # luu dan, loi giua chung khong mat
        print(f"[RESULT] {strategy}/{frequency}/k={k} moc {cutoffs[i]}: WRMSSE {s['wrmsse']:.4f}")

    def simulate(strategy, frequency, k, make_update):
        current, updated_to = base, 0
        for i in range(N_ORIGINS):
            updated = i in UPDATES.get(frequency, [])
            if updated:
                current = make_update(current, updated_to, i)
                updated_to = i
            record(strategy, frequency, k, i, current, updated_to, updated)

    # Hai kiem tra bat buoc chay truoc tien, sai thi dung ngay
    base = train(None, origins[0], BASE_TREES)
    check("Moc dau", score(base, 0)["wrmsse"], EXPECTED_FIRST)
    retrained = {4: train(None, origins[4], BASE_TREES)}
    check("Huan luyen lai moc cuoi", score(retrained[4], 4)["wrmsse"], EXPECTED_LAST_RETRAIN)

    def retrain(current, previous, i):
        if i not in retrained:
            retrained[i] = train(None, origins[i], BASE_TREES)
        return retrained[i]

    simulate("fixed", "none", 0, None)
    for frequency in UPDATES:
        simulate("retrain", frequency, 0, retrain)

    probe = frames[0][0]
    for frequency, ks in K_VALUES.items():
        for k in ks:
            def incremental(current, previous, i, k=k):
                old = current["model"]
                new = train(origins[previous], origins[i], k, init=old)
                # Kiem tra: that su noi tiep mo hinh cu, khong hoc lai tu dau
                assert new["model"].num_trees() == old.num_trees() + k
                assert np.allclose(new["model"].predict(probe, num_iteration=old.num_trees()),
                                   old.predict(probe, num_iteration=old.num_trees()))
                return new
            simulate("incremental", frequency, k, incremental)

    result = pd.DataFrame(rows)
    summary = result.groupby(["strategy", "frequency", "k"], as_index=False).agg(
        mean_wrmsse=("wrmsse", "mean"), mean_rmse=("rmse", "mean"),
        n_updates=("updated", "sum"), total_update_time_sec=("update_time_sec", "sum"))
    summary.to_csv(out_dir / f"update_summary_seed{SEED}.csv", index=False)
    print(summary.to_string(index=False))
    print(f"[DONE] Ket qua o {out_dir}")


if __name__ == "__main__":
    main()
