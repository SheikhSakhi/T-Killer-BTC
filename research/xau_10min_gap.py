"""Does the XAUUSDT-vs-index gap (research/xau_leadlag.py: IC ~ +0.02 at 1-10 min, stable) improve the 10-minute
sentinel? Same tape, same model, same walk-forward; with vs without the gap features. Adopt only if both halves improve.

python research/xau_10min_gap.py  -> results/xau_10min_gap.csv
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research"))
from tk import sentinel as S  # noqa: E402
import xau_leadlag as L  # noqa: E402


def gap_features(index, close):
    """index: index price per minute; close: XAUUSDT last trade per minute. Fresh divergence, level removed."""
    lp, li = np.log(close), np.log(index)
    ratio = (lp - li).rolling(60, min_periods=30).median().shift(1)
    gap = li + ratio - lp
    return pd.DataFrame({"gap": gap, "gap_chg5": gap.diff(5), "gap_avg5": gap.rolling(5).mean()})


def score(p, y):
    d = pd.DataFrame({"p": p, "y": y}).dropna().iloc[::S.H]
    d = d[d.y != 0]
    d["hit"] = (d.p >= 0.5) == (d.y > 0)
    half = d.index[0] + (d.index[-1] - d.index[0]) / 2
    out = {}
    for name, part in (("1st", d[d.index < half]), ("2nd", d[d.index >= half])):
        out[f"hit_{name}"] = part.hit.mean()
        out[f"maj_{name}"] = max((part.y > 0).mean(), (part.y < 0).mean())
        top = part[(part.p - 0.5).abs() >= 0.10]
        out[f"hit60_{name}"], out[f"n60_{name}"] = top.hit.mean(), len(top)
        pp = part.p.clip(1e-6, 1 - 1e-6)
        yy = (part.y > 0).astype(float)
        out[f"logloss_{name}"] = float(-np.mean(yy * np.log(pp) + (1 - yy) * np.log(1 - pp)))
    out["n"] = len(d)
    return out


def main():
    m = S.minutes(os.path.join(ROOT, "data", "hourly", "minutes"))
    X, y = S.features(m)
    idx = L.series("index").reindex(X.index)
    G = gap_features(idx, m["close"].asfreq("1min").ffill().reindex(X.index))
    ok = idx.notna()
    X, y, G = X[ok], y[ok], G[ok]
    rows = []
    for name, XX in (("base", X), ("base+gap", X.join(G))):
        p, yy = S.walk_forward(XX, y)
        rows.append(dict(model=name, **score(p, yy)))
        print(rows[-1], flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(ROOT, "results", "xau_10min_gap.csv"), index=False)
    pd.set_option("display.width", 220)
    print(t.round(4).to_string(index=False))
    print("minutes", len(X), X.index[0], "..", X.index[-1])


if __name__ == "__main__":
    main()
