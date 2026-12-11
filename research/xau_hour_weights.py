"""Which weights should the hourly linear model (tk/hourly.py) have? Walk-forward test of weight settings.

The owner asked to inspect and edit the model's weights. Editing them by eye on the hours we can see is curve fitting,
so every candidate set of weights is scored only on hours it never saw: refit every 7 days on all earlier hours
(archive features, ~1 year), predict the next 7 days. Candidates:
  live      the weights the server model has now (data/hourly/model.json), never refit: what it really did
  frozen    the server's starting weights w0
  l2_X      logistic regression refit weekly with L2 = X (server uses 1.0; smaller = bigger weights)
  flip      the live weights with the sign reversed (its confident calls were wrong on live hours)
  sign_k    only the k features whose sign was stable in both halves of the training data
  zero      always the majority side of the training window (no features)
Adopt a change only if it beats `zero` and the current setting in BOTH halves.

python research/xau_hour_weights.py      -> results/xau_hour_weights.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from tk import hourly as Hm  # noqa: E402


def data():
    R = Hm.build_raw_from_archive()
    X = Hm.features(R)[Hm.FEATS]
    y = (R["close"].shift(-1) > R["close"]).astype(float).where(R["close"].shift(-1).notna())
    ok = y.notna() & Hm.usable(X)
    return X[ok], y[ok]


def fit_l2(Z, y, l2):
    old = Hm.L2
    Hm.L2 = l2
    try:
        return Hm.fit(Z, y, steps=400, lr=0.1)
    finally:
        Hm.L2 = old


def walk(X, y, m, start_days=60, step_days=7):
    k = len(Hm.FEATS)
    w_live, w0 = np.array(m["w"][:k]), np.array(m["w0"][:k])
    b_live, b0 = m["b"], m["b0"]
    t0 = X.index[0] + pd.Timedelta(days=start_days)
    rows = []
    for s in pd.date_range(t0, X.index[-1], freq=f"{step_days}D"):
        tr, te = X.index < s - pd.Timedelta(hours=1), (X.index >= s) & (X.index < s + pd.Timedelta(days=step_days))
        if te.sum() == 0:
            continue
        mu, sd = X[tr].mean(), X[tr].std().replace(0, 1)
        Ztr, Zte = ((X[tr] - mu) / sd).fillna(0).values, ((X[te] - mu) / sd).fillna(0).values
        # server weights are on the server's own scaling (its mu/sd)
        Zs = ((X[te] - np.array(m["mu"][:k])) / np.array(m["sd"][:k])).fillna(0).values
        ytr, yte = y[tr].values, y[te].values
        P = {"live": Hm.sigmoid(Zs @ w_live + b_live), "frozen": Hm.sigmoid(Zs @ w0 + b0)}
        P["flip"] = 1 - P["live"]
        for l2 in (0.01, 0.1, 1.0, 10.0):
            w, b = fit_l2(Ztr, ytr, l2)
            P[f"l2_{l2:g}"] = Hm.sigmoid(Zte @ w + b)
        half = len(ytr) // 2
        ic1 = np.array([np.corrcoef(Ztr[:half, j], ytr[:half])[0, 1] for j in range(k)])
        ic2 = np.array([np.corrcoef(Ztr[half:, j], ytr[half:])[0, 1] for j in range(k)])
        stable = np.nan_to_num(np.sign(ic1) == np.sign(ic2)) & (np.minimum(abs(ic1), abs(ic2)) > 0.02)
        if stable.any():
            w, b = fit_l2(Ztr[:, stable], ytr, 1.0)
            P["sign_k"] = Hm.sigmoid(Zte[:, stable] @ w + b)
        else:
            P["sign_k"] = np.full(te.sum(), 0.5 + 1e-9 * (ytr.mean() - 0.5))
        P["zero"] = np.full(te.sum(), 0.6 if ytr.mean() >= 0.5 else 0.4)
        for name, p in P.items():
            for t, pi, yi in zip(X.index[te], p, yte):
                rows.append((t, name, pi, yi))
    return pd.DataFrame(rows, columns=["hour", "setting", "p_up", "y"])


def table(d, live_from):
    d["hit"] = ((d.p_up >= 0.5) == (d.y == 1)).astype(float)
    d["conf"] = (d.p_up - 0.5).abs()
    hours = np.sort(d.hour.unique())
    mid = hours[len(hours) // 2]
    out = []
    for name, g in d.groupby("setting"):
        r = dict(setting=name)
        for lab, s in (("1st", g[g.hour < mid]), ("2nd", g[g.hour >= mid]), ("since_live", g[g.hour >= live_from])):
            r[f"hit_{lab}"] = round(s.hit.mean(), 4)
            top = s[s.conf >= s.conf.quantile(0.7)]
            r[f"top30_{lab}"] = round(top.hit.mean(), 4)
            p = s.p_up.clip(1e-6, 1 - 1e-6)
            r[f"logloss_{lab}"] = round(float(-np.mean(s.y * np.log(p) + (1 - s.y) * np.log(1 - p))), 5)
        r["n"] = len(g)
        out.append(r)
    return pd.DataFrame(out).sort_values("hit_2nd", ascending=False)


def main():
    m = json.load(open(Hm.MODEL))
    X, y = data()
    d = walk(X, y, m)
    t = table(d, pd.Timestamp(m["trained_until"]))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    t.to_csv(os.path.join(ROOT, "results", "xau_hour_weights.csv"), index=False)
    pd.set_option("display.width", 200)
    print(f"hours {X.index[0]} .. {X.index[-1]}  n={len(X)}")
    print(t.to_string(index=False))
    k = len(Hm.FEATS)
    print("\nserver weights (standardised inputs), live vs start:")
    for f, a, b0 in sorted(zip(Hm.FEATS, m["w"][:k], m["w0"][:k]), key=lambda r: -abs(r[1])):
        print(f"  {f:10s} {a:+.4f}  (start {b0:+.4f})  {Hm.NAMES[f]}")
    for f, a in zip(Hm.LIVE_FEATS, m["w"][k:]):
        print(f"  {f:13s} {a:+.4f}  {Hm.NAMES[f]}")


if __name__ == "__main__":
    main()
