"""Hourly challenger: gradient-boosted trees on the live tape learn combinations of patterns for the next 60 minutes.

Features: the sentinel's per-minute tape features (flow, large trades, liquidations, book, OI, premium, returns,
volatility over 1/5/15/60 min, time of day). Rows: every minute (more training data), label = next-60-minute
direction. Walk-forward by day with a 60-minute purge; scored on non-overlapping hours (minute 0) against
"always the majority side" and "repeat the last hour". Prints the live forecast for the hour that just started.
python research/xau_hour_gbm.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tk import sentinel as S  # noqa: E402

H = 60


def main():
    m = S.minutes(os.path.join(S.ROOT, "data", "hourly", "minutes"))
    X, _ = S.features(m)
    c = m["close"].asfreq("1min").ffill().reindex(X.index)
    y = c.shift(-H) / c - 1
    prev = c / c.shift(H) - 1
    ok = y.notna()
    days = X.index.normalize().unique()
    p = pd.Series(np.nan, index=X.index)
    for d in days[7:]:
        tr = ok & (X.index < d - pd.Timedelta(minutes=H))
        te = (X.index >= d) & (X.index < d + pd.Timedelta(days=1))
        p[te] = S.new_model().fit(X[tr], (y[tr] > 0).astype(int)).predict_proba(X[te])[:, 1]
    d = pd.DataFrame({"p": p, "y": y, "prev": prev}).dropna()
    d = d[(d.index.minute == 0) & (d.y != 0)]
    d["hit"] = (d.p >= .5) == (d.y > 0)
    d["hit_rep"] = (d.prev > 0) == (d.y > 0)
    d["conf"] = (d.p - .5).abs()
    half = d.index[0] + (d.index[-1] - d.index[0]) / 2
    print(f"tape {X.index[0]} .. {X.index[-1]}; scored hours {len(d)}")
    for name, part in (("1st", d[d.index < half]), ("2nd", d[d.index >= half]), ("all", d)):
        maj = max((part.y > 0).mean(), (part.y < 0).mean())
        line = [f"{name}: model {part.hit.mean():.1%} (n={len(part)}), majority {maj:.1%}, repeat {part.hit_rep.mean():.1%}"]
        for lo in (0.05, 0.10):
            s = part[part.conf >= lo]
            line.append(f"conf≥{.5 + lo:.0%}: {s.hit.mean():.1%} n={len(s)}")
        print(" | ".join(line))
    model = S.new_model().fit(X[ok], (y[ok] > 0).astype(int))
    pnow = model.predict_proba(X.iloc[[-1]])[0, 1]
    print(f"NOW {X.index[-1]} price {c.iloc[-1]:.2f}: next 60 min UP {pnow:.1%}")
    # which patterns push the current forecast: change of probability when one feature is set to its median
    base = X.iloc[[-1]]
    eff = {}
    for col in X.columns:
        z = base.copy()
        z[col] = X[col].median()
        eff[col] = pnow - model.predict_proba(z)[0, 1]
    top = sorted(eff.items(), key=lambda kv: -abs(kv[1]))[:8]
    for col, e in top:
        pct = (X[col] < base[col].iloc[0]).mean()
        print(f"  {e * 100:+.1f} pp  {col} = {base[col].iloc[0]:.4g} (above {pct:.0%} of minutes)")


if __name__ == "__main__":
    main()
