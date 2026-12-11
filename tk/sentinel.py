"""XAUUSDT 10-minute sentinel: every 10 minutes forecast the next 10 minutes from the live tape and keep score.

The model (gradient-boosted trees) learns combinations of tape patterns: aggressive flow, large trades,
liquidations, order book, open interest, premium, returns and volatility over 1/5/15/60 minutes, time of day.
Each night (--train) it is re-fitted on all tape so far and checked walk-forward (train on earlier days, predict the
next day it has not seen); that out-of-sample record by confidence level is data/sentinel/calibration.csv.
Each run scores the forecasts made 10 minutes ago against the real price, and compares the model with two
baselines: "the last 10 minutes repeat" and "the side that won most windows in the last 24 hours".
An alert is emailed only when the current confidence level has proven itself both out of sample and live.

python -m tk.sentinel            # one 10-minute step (server timer)
python -m tk.sentinel --train    # nightly re-fit and walk-forward check
"""
import glob
import os
import pickle
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MIN_DIR = os.path.join(ROOT, "cache", "minutes")
DIR = os.path.join(ROOT, "data", "sentinel")
LOG = os.path.join(DIR, "log.csv")
CAL = os.path.join(DIR, "calibration.csv")
MODEL = os.path.join(ROOT, "cache", "sentinel_model.pkl")
H = 10                       # minutes ahead
BUCKETS = [0.0, 0.05, 0.10, 0.15]   # confidence |p - 0.5| from
ALERT_HIT, ALERT_N_OOS, ALERT_N_LIVE = 0.58, 200, 100
LOG_COLS = ["time", "close", "p_up", "side", "conf", "base_repeat", "base_majority",
            "close_after", "move", "hit", "hit_repeat", "hit_majority"]


def minutes(src=None, days=None):
    files = sorted(glob.glob(os.path.join(src or MIN_DIR, "*.csv")))
    if days:
        files = files[-days:]
    m = pd.concat(pd.read_csv(f) for f in files)
    m["minute"] = pd.to_datetime(m["minute"])
    g = m.groupby("minute")           # a late trade can produce a second row for the same minute
    return g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                 buy=("buy_usd", "sum"), sell=("sell_usd", "sum"), big_buy=("big_buy_usd", "sum"),
                 big_sell=("big_sell_usd", "sum"), liq_long=("liq_long_usd", "sum"), liq_short=("liq_short_usd", "sum"),
                 b5=("book5_imb", "mean"), b20=("book20_imb", "mean"), b5_end=("book5_imb_end", "last"),
                 prem=("premium", "last"), oi=("oi", "last"))


def features(m):
    """One row per minute, built from that minute and earlier ones only. y = next-10-minute return (NaN at the end)."""
    m = m.asfreq("1min")
    vol = (m["buy"] + m["sell"]).fillna(0)
    flow = (m["buy"] - m["sell"]).fillna(0)
    big = (m["big_buy"] - m["big_sell"]).fillna(0)
    liq = (m["liq_long"] - m["liq_short"]).fillna(0)
    c = m["close"].ffill()
    r1 = np.log(c).diff()
    X = pd.DataFrame(index=m.index)
    for w in (1, 5, 15, 60):
        v = vol.rolling(w).sum()
        X[f"flow_{w}"] = flow.rolling(w).sum() / v
        X[f"big_{w}"] = big.rolling(w).sum() / v
        X[f"liq_{w}"] = liq.rolling(w).sum() / v
        X[f"ret_{w}"] = c / c.shift(w) - 1
        X[f"vol_{w}"] = np.log(v + 1) - np.log(vol.rolling(1440, min_periods=200).mean() * w + 1)
    for w in (15, 60):
        X[f"rv_{w}"] = r1.rolling(w).std()
        X[f"oi_{w}"] = m["oi"].ffill() / m["oi"].ffill().shift(w) - 1
        X[f"b5chg_{w}"] = m["b5"].ffill() - m["b5"].ffill().shift(w)
    X["b5"] = m["b5"].ffill()
    X["b5_end"] = m["b5_end"].ffill()
    X["b20"] = m["b20"].ffill()
    X["prem"] = m["prem"].ffill()
    X["prem_chg15"] = X["prem"] - X["prem"].shift(15)
    X["pos_60"] = (c - c.rolling(60).min()) / (c.rolling(60).max() - c.rolling(60).min())
    X["hour"] = m.index.hour
    X["minute"] = m.index.minute
    X = X.replace([np.inf, -np.inf], np.nan)
    y = c.shift(-H) / c - 1
    keep = m["close"].notna()
    return X[keep], y[keep]


def new_model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200,
                                          l2_regularization=1.0, random_state=0)


def walk_forward(X, y, min_days=7):
    """Out-of-sample probability for every minute after the first `min_days` days."""
    ok = y.notna()
    X, y = X[ok], y[ok]
    days = X.index.normalize().unique()
    p = pd.Series(np.nan, index=X.index)
    for d in days[min_days:]:
        tr = X.index < d - pd.Timedelta(minutes=H)          # purge: labels of training rows are known before d
        te = (X.index >= d) & (X.index < d + pd.Timedelta(days=1))
        p[te] = new_model().fit(X[tr], (y[tr] > 0).astype(int)).predict_proba(X[te])[:, 1]
    return p, y


def calibration(p, y):
    """Hit rate by confidence level on non-overlapping windows, per half and overall, plus the 'always the
    majority side' baseline for the same windows so a falling month does not look like skill."""
    d = pd.DataFrame({"p": p, "y": y}).dropna().iloc[::H]
    d = d[d.y != 0]
    d["hit"] = (d.p >= 0.5) == (d.y > 0)
    d["conf"] = (d.p - 0.5).abs()
    half = d.index[0] + (d.index[-1] - d.index[0]) / 2
    rows = []
    for name, part in (("1st", d[d.index < half]), ("2nd", d[d.index >= half]), ("all", d)):
        majority = max((part.y > 0).mean(), (part.y < 0).mean())
        for lo in BUCKETS:
            s = part[part.conf >= lo]
            rows.append(dict(half=name, conf_from=lo, n=len(s), hit=round(s.hit.mean(), 4) if len(s) else np.nan,
                             majority=round(majority, 4)))
    return pd.DataFrame(rows)


def train(src=None):
    m = minutes(src)
    X, y = features(m)
    p, yy = walk_forward(X, y)
    cal = calibration(p, yy)
    ok = y.notna()
    model = new_model().fit(X[ok], (y[ok] > 0).astype(int))
    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    with open(MODEL, "wb") as f:
        pickle.dump(dict(model=model, columns=list(X.columns), trained_until=str(X[ok].index[-1])), f)
    os.makedirs(DIR, exist_ok=True)
    cal.to_csv(CAL, index=False)
    return cal


def bucket(conf):
    return max(b for b in BUCKETS if conf >= b)


def proven(cal, log, conf):
    """True when this confidence level beat the majority baseline out of sample in both halves and live."""
    b = bucket(conf)
    if b == 0.0 or cal is None:
        return False
    c = cal[cal.conf_from == b].set_index("half")
    if any(c.loc[h, "n"] < ALERT_N_OOS / 2 or c.loc[h, "hit"] < max(ALERT_HIT, c.loc[h, "majority"] + 0.03)
           for h in ("1st", "2nd")):
        return False
    live = log.dropna(subset=["hit"])
    live = live[live.conf >= b]
    return len(live) >= ALERT_N_LIVE and live.hit.mean() >= ALERT_HIT and live.hit.mean() > live.hit_majority.mean() + 0.03


def score(log, m):
    """Fill the outcome of forecasts whose 10 minutes have passed."""
    c = m["close"]
    for i in log.index[log["hit"].isna() & log["move"].isna()]:   # a zero move stays hit=NaN but is done
        t = pd.Timestamp(log.at[i, "time"]) + pd.Timedelta(minutes=H)
        if t > c.index[-1] or t < c.index[0]:                      # not yet, or older than the loaded tape
            continue
        after = c[:t].iloc[-1]
        move = after / log.at[i, "close"] - 1
        log.loc[i, ["close_after", "move"]] = [after, move]
        if move == 0:
            log.loc[i, ["hit", "hit_repeat", "hit_majority"]] = np.nan, np.nan, np.nan
            log.at[i, "move"] = 0.0
            continue
        up = float(move > 0)
        log.at[i, "hit"] = float((log.at[i, "side"] > 0) == up)
        log.at[i, "hit_repeat"] = float((log.at[i, "base_repeat"] > 0) == up)
        log.at[i, "hit_majority"] = float((log.at[i, "base_majority"] > 0) == up)
    return log


def summary(log, cal, row, alert):
    done = log.dropna(subset=["hit"])
    pct = lambda s: f"{s.mean():.0%} из {len(s)}" if len(s) else "нет данных"
    side = "ВВЕРХ" if row["side"] > 0 else "ВНИЗ"
    L = [f"XAUUSDT, следующие 10 минут от {row['time']} UTC: {side} {max(row['p_up'], 1 - row['p_up']):.0%} "
         f"(цена {row['close']:,.2f})",
         f"Сигнал: {'ДА, уровень уверенности подтверждён историей и живым счётом' if alert else 'нет (уверенность не подтверждена)'}",
         "", "Счёт по 10-минутным окнам (модель / «повтор прошлых 10 мин» / «сторона большинства за 24 ч»):"]
    for name, n in (("последние 6 ч", 36), ("последние 24 ч", 144), ("всё время", None)):
        s = done if n is None else done.tail(n)
        L.append(f"  {name}: {pct(s.hit)} / {pct(s.hit_repeat)} / {pct(s.hit_majority)}")
    for b in BUCKETS[1:]:
        s = done[done.conf >= b]
        L.append(f"  при уверенности от {0.5 + b:.0%}: модель {pct(s.hit)}, большинство {pct(s.hit_majority)}")
    if cal is not None:
        L += ["", "Проверка на днях, которых модель не видела (walk-forward, ночное переобучение):"]
        for _, r in cal.iterrows():
            L.append(f"  {r['half']:>3} половина, уверенность от {0.5 + r['conf_from']:.0%}: верно {r['hit']:.1%} "
                     f"из {int(r['n'])}, «всегда большинство» {r['majority']:.1%}")
    return "\n".join(L)


def step(src=None, now=None, email=True):
    m = minutes(src, days=3)
    X, _ = features(m)
    if not os.path.exists(MODEL):                # first run on a new server: train once
        train(src)
    with open(MODEL, "rb") as f:
        bundle = pickle.load(f)
    x = X[bundle["columns"]].iloc[[-1]]
    t = X.index[-1]
    p = float(bundle["model"].predict_proba(x)[0, 1])
    log = pd.read_csv(LOG) if os.path.exists(LOG) else pd.DataFrame(columns=LOG_COLS)
    log = score(log, m)
    c = m["close"]
    last10 = np.sign(c.iloc[-1] - c[:t - pd.Timedelta(minutes=H)].iloc[-1]) or 1
    w = c[t - pd.Timedelta(hours=24):]
    ups = (w.iloc[H::H].values > w.iloc[:-H:H].values[:len(w.iloc[H::H])]).mean() if len(w) > 2 * H else 0.5
    row = dict(time=str(t), close=float(c.iloc[-1]), p_up=round(p, 4), side=1 if p >= 0.5 else -1,
               conf=round(abs(p - 0.5), 4), base_repeat=int(last10), base_majority=1 if ups >= 0.5 else -1)
    if len(log) and str(log["time"].iloc[-1]) == row["time"]:
        return log, None
    log = pd.concat([log, pd.DataFrame([row])], ignore_index=True)[LOG_COLS]
    cal = pd.read_csv(CAL) if os.path.exists(CAL) else None
    alert = proven(cal, log, row["conf"])
    text = summary(log, cal, row, alert)
    os.makedirs(DIR, exist_ok=True)
    log.to_csv(LOG, index=False)
    with open(os.path.join(DIR, "latest.md"), "w") as f:
        f.write(f"# Sentinel {row['time']} UTC\n\n```\n{text}\n```\n")
    if alert and email:
        from tk import notify
        notify.email(f"XAU 10 мин: {'ВВЕРХ' if row['side'] > 0 else 'ВНИЗ'} {max(p, 1 - p):.0%} (подтверждено)", text)
    return log, text


def main():
    try:
        if "--train" in sys.argv:
            print(train().to_string(index=False))
        else:
            _, text = step()
            print(text or "already done for this minute")
    except Exception:
        import traceback
        os.makedirs(DIR, exist_ok=True)
        with open(os.path.join(DIR, "errors.log"), "a") as f:
            f.write(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} {traceback.format_exc()}\n")
        raise


if __name__ == "__main__":
    main()
