"""
Phan xu ly cua streaming MO HINH 2, tach rieng khoi Spark de kiem tra duoc bang du lieu gia.

Y nghia: khi ban ghi doanh so ngay d cua mot chuoi den, du bao luon ngay d+28 cho chuoi do.
Mo hinh 2 chi dung doanh so <= t-28, nen du bao ngay t = d+28 chi can lich su toi ngay d cua chinh chuoi do.
Lich, gia va co giam gia (ke ca gia tuong lai) lay tu calendar.csv va sell_prices.csv nap luc khoi dong:
gia la thong tin biet truoc, giong cach cham offline.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import table1_s28 as T

STORES_ALL = ["CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3"]
DEPTS = ["FOODS_1", "FOODS_2", "FOODS_3", "HOBBIES_1", "HOBBIES_2", "HOUSEHOLD_1", "HOUSEHOLD_2"]
CATS_ = ["FOODS", "HOBBIES", "HOUSEHOLD"]
STATES = ["CA", "TX", "WI"]
NEED_DAYS = max(T.STAT_W) + T.SHIFT - 1     # du bao ngay t can doanh so tu t-167 toi t-28


def build_context(data_dir, stores):
    """Ngu canh cho cac chuoi cua 'stores', danh chi so theo ngay lich (d_1 = 0), KHONG doc doanh so."""
    data_dir = Path(data_dir)
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    meta = pd.read_csv(data_dir / "sales_train_evaluation.csv", usecols=id_cols)
    meta = meta[meta.store_id.isin(stores)].reset_index(drop=True)
    calendar = pd.read_csv(data_dir / "calendar.csv", parse_dates=["date"])
    prices = pd.read_csv(data_dir / "sell_prices.csv",
                         dtype={"store_id": "category", "item_id": "category",
                                "wm_yr_wk": "int32", "sell_price": "float64"})
    prices = prices[prices.store_id.isin(stores)]
    cal = calendar.sort_values("date").reset_index(drop=True)
    weeks, week_pos = np.unique(cal.wm_yr_wk.to_numpy(), return_inverse=True)
    table = prices.pivot_table(index=["store_id", "item_id"], columns="wm_yr_wk",
                               values="sell_price", observed=True)
    keys = pd.MultiIndex.from_arrays([meta.store_id, meta.item_id])
    price = table.reindex(index=keys, columns=weeks).to_numpy(dtype="float32")[:, week_pos]
    state = meta.state_id.to_numpy()
    names = sorted(set(state))
    ctx = dict(meta=meta, calendar=calendar, prices=prices, price=price,
               snap=np.stack([cal[f"snap_{s}"].to_numpy() for s in names]).astype("float32"),
               snap_of=np.array([names.index(s) for s in state]),
               wday=cal.wday.to_numpy(), month=cal.month.to_numpy(),
               event=cal.event_name_1.notna().to_numpy().astype("float32"),
               static=np.stack([meta.store_id.map({v: i for i, v in enumerate(STORES_ALL)}),
                                meta.dept_id.map({v: i for i, v in enumerate(DEPTS)}),
                                meta.cat_id.map({v: i for i, v in enumerate(CATS_)}),
                                meta.state_id.map({v: i for i, v in enumerate(STATES)})], 1))
    ctx["disc"] = T.discount_flags(ctx)
    ctx["day_index"] = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(cal.date)}
    ctx["dates"] = cal.date.dt.strftime("%Y-%m-%d").to_numpy()
    return ctx


def slice_ctx(ctx, rows):
    out = dict(ctx)
    for k in ("static", "price", "disc"):
        out[k] = ctx[k][rows]
    out["snap_of"] = ctx["snap_of"][rows]
    return out


class Scorer:
    def __init__(self, ctx, booster, forecast_from, forecast_to):
        self.ctx, self.booster = ctx, booster
        n, days = ctx["price"].shape
        # order="F" giong mang doanh so luc train (load_sales tra mang luu theo cot): numpy cong theo
        # thu tu khac nhau giua hai kieu luu, std lech ~1e-6 va co the doi nhanh cay
        self.hist = np.full((n, days), np.nan, dtype="float32", order="F")   # NaN = chua nhan
        # ngay chua co gia = san pham chua ban, M5 ghi doanh so 0 (giong ban offline)
        self.hist[np.isnan(ctx["price"])] = 0.0
        self.row_of = {(s, i): r for r, (s, i) in enumerate(zip(ctx["meta"].store_id, ctx["meta"].item_id))}
        self.t_from = ctx["day_index"][forecast_from]       # ngay du bao dau tien (vd 2016-04-25)
        self.t_to = ctx["day_index"][forecast_to]           # ngay du bao cuoi cung (vd 2016-05-22)

    def process(self, pdf):
        """pdf: cac ban ghi cua mot micro-batch (store_id, item_id, date, sales, ...).
        Tra ve (bang du bao, so ban ghi bo qua vi thieu lich su)."""
        rows = np.array([self.row_of.get((s, i), -1) for s, i in zip(pdf.store_id, pdf.item_id)])
        days = np.array([self.ctx["day_index"].get(d, -1) for d in pdf.date])
        ok = (rows >= 0) & (days >= 0)
        pdf, rows, days = pdf[ok], rows[ok], days[ok]
        self.hist[rows, days] = pdf.sales.to_numpy(dtype="float32")

        out, skipped = [], 0
        target = days + T.SHIFT
        want = (target >= self.t_from) & (target <= self.t_to)
        for d in np.unique(days[want]):
            sel = np.nonzero(want & (days == d))[0]
            r = rows[sel]
            t = d + T.SHIFT
            window = self.hist[r, t - NEED_DAYS:d + 1]          # ngay t-167 .. t-28
            full = ~np.isnan(window).any(1)
            skipped += int((~full).sum())
            if not full.any():
                continue
            sel, r = sel[full], r[full]
            # tinh cho ca cua hang roi lay dong, cung cach tinh luc train
            X = T.feats43(self.ctx, self.hist, t, self.ctx["disc"])[r]
            pred = np.clip(self.booster.predict(X), 0, None)
            part = pdf.iloc[sel][["id", "store_id", "item_id", "date", "ingest_ts"]].reset_index(drop=True)
            part["target_date"] = self.ctx["dates"][t]
            part["y_pred"] = pred
            out.append(pd.concat([part, pd.DataFrame(X, columns=T.FEATS)], axis=1))
        res = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
        return res, skipped
