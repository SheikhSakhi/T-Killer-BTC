"""Hourly challenger: gradient-boosted trees learn combinations of tape patterns for the next 60 minutes.

Runs inside the hourly job next to the online logistic model (the champion) and adds its own section to the same
email. Inputs: the sentinel's per-minute tape features (flow, large trades, liquidations, order book, open interest,
premium, returns and volatility over 1/5/15/60 minutes, time of day); a tree model can learn combinations such as
"large buyers + crowd short + shorts liquidated" that a linear model cannot.
Every row is a minute (more training data); the label is the direction of the next 60 minutes. Each night (--train)
the model is re-fitted on all tape and checked walk-forward (train on earlier days, predict the next day it has not
seen), scored on whole hours; that record is data/hourly_gbm/calibration.csv. Each hour it scores its previous
forecast against the real price and keeps a running record next to the champion and two simple baselines.

python -m tk.hourly_gbm --train      # nightly (run from deploy/run.sh daily)
"""
import os
import pickle
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from tk import sentinel as S

ROOT = S.ROOT
DIR = os.path.join(ROOT, "data", "hourly_gbm")
LOG = os.path.join(DIR, "log.csv")
CAL = os.path.join(DIR, "calibration.csv")
MODEL = os.path.join(ROOT, "cache", "hourly_gbm.pkl")
H = 60
LOG_COLS = ["hour", "close", "p_up", "base_repeat", "close_after", "move", "hit", "hit_repeat"]


def dataset(src=None, days=None):
    m = S.minutes(src, days=days)
    X, _ = S.features(m)
    c = m["close"].asfreq("1min").ffill().reindex(X.index)
    y = c.shift(-H) / c - 1
    return X, y, c


def walk_forward(X, y, min_days=7):
    ok = y.notna()
    days = X.index.normalize().unique()
    p = pd.Series(np.nan, index=X.index)
    for d in days[min_days:]:
        tr = ok & (X.index < d - pd.Timedelta(minutes=H))       # purge: labels of training rows end before d
        te = (X.index >= d) & (X.index < d + pd.Timedelta(days=1))
        if tr.sum() < 1000 or not te.any():
            continue
        p[te] = S.new_model().fit(X[tr], (y[tr] > 0).astype(int)).predict_proba(X[te])[:, 1]
    return p


def calibration(p, y, c):
    """Hit rate on whole hours (the last minute of each hour, as used live), by confidence and half, with the
    'always the majority side' and 'repeat the last hour' baselines on the same hours."""
    prev = c / c.shift(H) - 1
    d = pd.DataFrame({"p": p, "y": y, "prev": prev}).dropna()
    d = d[(d.index.minute == 59) & (d.y != 0)]
    d["hit"] = (d.p >= 0.5) == (d.y > 0)
    d["hit_repeat"] = (d.prev > 0) == (d.y > 0)
    d["conf"] = (d.p - 0.5).abs()
    half = d.index[0] + (d.index[-1] - d.index[0]) / 2
    rows = []
    for name, part in (("1st", d[d.index < half]), ("2nd", d[d.index >= half]), ("all", d)):
        majority = max((part.y > 0).mean(), (part.y < 0).mean())
        for lo in S.BUCKETS:
            s = part[part.conf >= lo]
            rows.append(dict(half=name, conf_from=lo, n=len(s), hit=round(s.hit.mean(), 4) if len(s) else np.nan,
                             majority=round(majority, 4), repeat=round(part.hit_repeat.mean(), 4)))
    return pd.DataFrame(rows)


def train(src=None):
    X, y, c = dataset(src)
    cal = calibration(walk_forward(X, y), y, c)
    ok = y.notna()
    model = S.new_model().fit(X[ok], (y[ok] > 0).astype(int))
    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    with open(MODEL, "wb") as f:
        pickle.dump(dict(model=model, columns=list(X.columns), trained_until=str(X[ok].index[-1]),
                         median=X.median().to_dict()), f)
    os.makedirs(DIR, exist_ok=True)
    cal.to_csv(CAL, index=False)
    return cal


def drivers(bundle, X, x, p, k=6):
    """Which patterns move this forecast: probability change when one input is set to its usual (median) value."""
    model, out = bundle["model"], []
    for col in bundle["columns"]:
        z = x.copy()
        z[col] = bundle["median"].get(col, X[col].median())
        out.append((p - model.predict_proba(z)[0, 1], col, x[col].iloc[0], (X[col] < x[col].iloc[0]).mean()))
    return sorted(out, key=lambda r: -abs(r[0]))[:k]


NAMES = {"flow": "агрессивные покупки минус продажи", "big": "крупные сделки (≥50k$) чистые",
         "liq": "ликвидации лонгов минус шортов", "ret": "движение цены", "vol": "объём к норме",
         "rv": "волатильность", "oi": "открытый интерес", "b5chg": "изменение перевеса стакана (5 ур.)",
         "b5": "перевес стакана (5 ур.), среднее за минуту", "b5_end": "перевес стакана (5 ур.)",
         "b20": "перевес стакана (20 ур.)", "prem": "премия фьючерса", "prem_chg15": "изменение премии за 15 мин",
         "pos_60": "место цены в диапазоне 60 мин", "hour": "час суток (UTC)", "minute": "минута"}


def name(col):
    if col in NAMES:
        return NAMES[col]
    base, _, w = col.rpartition("_")
    return f"{NAMES.get(base, base)} за {w} мин" if w.isdigit() else col


def score(log, c):
    for i in log.index[log["hit"].isna() & log["move"].isna()]:   # a zero move stays hit=NaN but is done
        t = pd.Timestamp(log.at[i, "hour"]) + pd.Timedelta(minutes=H)
        if t > c.index[-1] or t < c.index[0]:                      # not yet, or older than the loaded tape
            continue
        after = c[:t].iloc[-1]
        move = after / log.at[i, "close"] - 1
        log.loc[i, ["close_after", "move"]] = [after, move]
        if move != 0:
            log.at[i, "hit"] = float((log.at[i, "p_up"] >= 0.5) == (move > 0))
            log.at[i, "hit_repeat"] = float((log.at[i, "base_repeat"] > 0) == (move > 0))
    return log


def step(t_next, src=None, champion=None):
    """Forecast the hour that starts at t_next from the tape up to its last closed minute; return the email section.
    champion: the hourly log (data/hourly/log.csv) to compare against on the same hours."""
    if not os.path.exists(MODEL):
        train(src)
    with open(MODEL, "rb") as f:
        bundle = pickle.load(f)
    X, _, c = dataset(src, days=3)
    t0 = pd.Timestamp(t_next) - pd.Timedelta(minutes=1)          # last minute of the hour that just closed
    X, c = X.loc[:t0], c.loc[:t0]
    x = X[bundle["columns"]].iloc[[-1]]
    p = float(bundle["model"].predict_proba(x)[0, 1])
    log = pd.read_csv(LOG) if os.path.exists(LOG) else pd.DataFrame(columns=LOG_COLS)
    full_c = dataset(src, days=3)[2]
    log = score(log, full_c)
    if not (len(log) and str(log["hour"].iloc[-1]) == str(pd.Timestamp(t_next))):
        prev = c.iloc[-1] / c[:t0 - pd.Timedelta(minutes=H)].iloc[-1] - 1 if len(c) > H else 0
        log = pd.concat([log, pd.DataFrame([dict(hour=str(pd.Timestamp(t_next)), close=float(c.iloc[-1]), p_up=round(p, 4),
                                                 base_repeat=1 if prev > 0 else -1)])], ignore_index=True)[LOG_COLS]
    os.makedirs(DIR, exist_ok=True)
    log.to_csv(LOG, index=False)
    side = "ВВЕРХ" if p >= 0.5 else "ВНИЗ"
    L = [f"5. ВТОРАЯ МОДЕЛЬ (деревья решений: учит сочетания паттернов ленты): {side} {max(p, 1 - p):.1%}",
         f"   Обучена до {bundle['trained_until']} UTC; данные до {X.index[-1]} UTC",
         "   Что двигает её прогноз (сдвиг вероятности роста, если этот паттерн убрать до обычного уровня):"]
    for e, col, v, pct in drivers(bundle, X[bundle["columns"]], x, p):
        L.append(f"     {e * 100:+.1f} п.п.  {name(col)}: {v:.4g} (выше {pct:.0%} минут)")
    done = log.dropna(subset=["hit"])
    pct = lambda s: f"{s.mean():.0%} из {len(s)}" if len(s) else "нет данных"
    L.append(f"   Живой счёт: последние 24 ч {pct(done.tail(24).hit)} · всё время {pct(done.hit)} · "
             f"«повтор прошлого часа» {pct(done.hit_repeat)}")
    if champion is not None and len(done):
        ch = champion.dropna(subset=["hit"]).set_index("hour")["hit"]
        both = done.set_index("hour")[["hit"]].join(ch.rename("champ"), how="inner")
        if len(both):
            L.append(f"   На тех же {len(both)} часах: деревья {both.hit.mean():.0%}, первая модель {both.champ.mean():.0%}")
    if os.path.exists(CAL):
        cal = pd.read_csv(CAL)
        a = cal[cal.half != "all"]
        L.append("   Проверка на днях, которых она не видела: " + "; ".join(
            f"{r.half} половина {r.hit:.1%} при «всегда большинство» {r.majority:.1%}"
            for r in a[a.conf_from == 0].itertuples()))
    with open(os.path.join(DIR, "latest.md"), "w") as f:
        f.write("```\n" + "\n".join(L) + "\n```\n")
    return "\n".join(L), p


def main():
    try:
        if "--train" in sys.argv:
            print(train().to_string(index=False))
    except Exception:
        import traceback
        os.makedirs(DIR, exist_ok=True)
        with open(os.path.join(DIR, "errors.log"), "a") as f:
            f.write(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} {traceback.format_exc()}\n")
        raise


if __name__ == "__main__":
    main()
