"""Cross-venue lead-lag: does PAXGUSDT, XAGUSDT or the gold index price move first, and XAUUSDT follow?

Data: Binance archive (data.binance.vision) 1-minute bars, 2025-12 .. yesterday:
  XAUUSDT futures (last trade), XAUUSDT index price (composite of spot gold venues), PAXGUSDT futures, XAGUSDT futures.

Pre-registered tests (all counted in MEMORY.md Tried):
  A. Lagged correlation: corr(XAU return in minute t, source return in minute t-k), k = 1, 2, 3.  3 sources x 3 lags.
  B. Gap: at the close of minute t, how far is XAU from where the source says it should be?
       gap = log(source / source_rolling_ratio) - log(XAU)  (ratio = 60-min median of XAU/source, so the level
       difference between instruments cancels and only the fresh divergence stays)
     IC of the gap with the XAU return over the next 1, 5, 10, 60 minutes, by half.        3 sources x 4 horizons.
  C. Tradable? Top 1% |gap| minutes: average XAU move in the gap's direction over the next 1, 5, 10 minutes,
     against the 0.08% taker round trip.                                                 3 sources x 3 horizons.
A source "leads" only if the sign holds in both halves and |IC| >= 2 standard errors in each.

python research/xau_leadlag.py   -> results/xau_leadlag.csv
"""
import io
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "cache", "leadlag")
BASE = "https://data.binance.vision/data/futures/um"
SRC = {"xau": ("klines", "XAUUSDT"), "index": ("indexPriceKlines", "XAUUSDT"),
       "paxg": ("klines", "PAXGUSDT"), "xag": ("klines", "XAGUSDT")}
COST = 0.0008
S = requests.Session()


def _get(url):
    r = S.get(url, timeout=120)
    if r.status_code != 200:
        return None
    raw = zipfile.ZipFile(io.BytesIO(r.content))
    raw = raw.open(raw.namelist()[0]).read()
    first = raw[:100].decode(errors="ignore").split(",")[0]
    d = pd.read_csv(io.BytesIO(raw), header=0 if any(c.isalpha() for c in first) else None, usecols=[0, 4])
    d.columns = ["t", "close"]
    return d


def series(name, start="2025-12", today=None):
    path = os.path.join(OUT, f"{name}.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)["close"]
    kind, sym = SRC[name]
    today = pd.Timestamp(today or pd.Timestamp.utcnow().date())
    months = pd.period_range(start, today.to_period("M") - 1, freq="M")
    urls = [f"{BASE}/monthly/{kind}/{sym}/1m/{sym}-1m-{m}.zip" for m in months]
    days = pd.date_range(today.replace(day=1), today - pd.Timedelta(days=1))
    urls += [f"{BASE}/daily/{kind}/{sym}/1m/{sym}-1m-{d.date()}.zip" for d in days]
    with ThreadPoolExecutor(8) as ex:
        parts = [p for p in ex.map(_get, urls) if p is not None]
    d = pd.concat(parts)
    d["t"] = pd.to_datetime(d["t"].astype("int64"), unit="ms")
    s = d.drop_duplicates("t").set_index("t")["close"].astype(float).sort_index()
    os.makedirs(OUT, exist_ok=True)
    s.to_frame().to_parquet(path)
    return s


def ic_halves(x, y):
    ok = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    mid = len(x) // 2
    out = []
    for a, b in ((x[:mid], y[:mid]), (x[mid:], y[mid:])):
        r = a.rank().corr(b.rank())
        out.append((r, 1 / np.sqrt(len(a))))
    return out


def main():
    P = pd.DataFrame({k: series(k) for k in SRC}).dropna()
    P = P[P.index >= P.index[0] + pd.Timedelta(days=1)]
    lp = np.log(P)
    r = lp.diff()
    rows = []
    print(f"minutes {len(P)}  {P.index[0]} .. {P.index[-1]}")
    for s in ("index", "paxg", "xag"):
        # A. lagged correlation of 1-minute returns
        for k in (0, 1, 2, 3):
            (r1, se1), (r2, se2) = ic_halves(r[s].shift(k), r["xau"])
            rows.append(dict(test="A_lagcorr", source=s, h=k, ic_1st=r1, ic_2nd=r2, se=max(se1, se2)))
        # B. gap: fresh divergence of XAU from the source
        ratio = (lp["xau"] - lp[s]).rolling(60, min_periods=30).median().shift(1)
        gap = (lp[s] + ratio) - lp["xau"]
        for h in (1, 5, 10, 60):
            fwd = lp["xau"].shift(-h) - lp["xau"]
            (r1, se1), (r2, se2) = ic_halves(gap, fwd)
            rows.append(dict(test="B_gap_ic", source=s, h=h, ic_1st=r1, ic_2nd=r2, se=max(se1, se2)))
        # C. tradable: top 1% |gap|, XAU move in the gap's direction
        thr = gap.abs().quantile(0.99)
        sel = gap.abs() >= thr
        mid = P.index[len(P) // 2]
        for h in (1, 5, 10):
            fwd = (lp["xau"].shift(-h) - lp["xau"]) * np.sign(gap)
            a, b = fwd[sel & (P.index < mid)].dropna(), fwd[sel & (P.index >= mid)].dropna()
            rows.append(dict(test="C_top1pct_move", source=s, h=h, ic_1st=a.mean(), ic_2nd=b.mean(),
                             se=max(a.std() / np.sqrt(len(a)), b.std() / np.sqrt(len(b))), n=len(a) + len(b),
                             gap_thr=thr, hit_1st=(a > 0).mean(), hit_2nd=(b > 0).mean()))
    t = pd.DataFrame(rows)
    t["stable"] = (np.sign(t.ic_1st) == np.sign(t.ic_2nd)) & (np.minimum(t.ic_1st.abs(), t.ic_2nd.abs()) >= 2 * t.se)
    t.loc[t.test == "C_top1pct_move", "beats_cost"] = np.minimum(t.ic_1st, t.ic_2nd) > COST
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    t.to_csv(os.path.join(ROOT, "results", "xau_leadlag.csv"), index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda v: f"{v:.5f}")
    print(t.to_string(index=False))
    print("\ncontemporaneous 1-min return corr with XAU:", {s: round(r[s].corr(r["xau"]), 3) for s in ("index", "paxg", "xag")})


if __name__ == "__main__":
    sys.exit(main())
