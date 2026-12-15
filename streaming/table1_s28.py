"""
Dac trung cua MO HINH 2 (Bang I bai #43 tren M5, moi dac trung doanh so ket thuc tai t-28).
Ban sao KHONG phu thuoc torch cua cac ham trong hybrid43_s28.py, de chay trong container Spark.
Phai giong het hybrid43_s28.feats43: kiem tra bang test_table1_s28.py truoc khi dung.
ctx can: calendar, prices, meta (store_id, item_id), static (n x 4), month, wday, event (theo ngay lich),
snap (so bang x ngay), snap_of (n), price (n x ngay lich).
"""
import numpy as np
import pandas as pd

HORIZON = 28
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


