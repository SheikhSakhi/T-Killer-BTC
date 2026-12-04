import numpy as np
import pandas as pd

from tk import collect, hourly_gbm as G


def write_tape(path, days=9, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-11-01", periods=days * 1440, freq="1min")
    c = 3600 * np.exp(np.cumsum(rng.normal(0, 3e-4, len(idx))))
    df = pd.DataFrame(dict(minute=idx.strftime("%Y-%m-%d %H:%M"), open=c, high=c, low=c, close=c,
                           buy_usd=rng.uniform(1e5, 1e6, len(idx)), sell_usd=rng.uniform(1e5, 1e6, len(idx)), trades=10,
                           big_buy_usd=0.0, big_sell_usd=0.0, book5_imb=rng.normal(0, .2, len(idx)),
                           book20_imb=0.0, book5_imb_end=0.0, book20_imb_end=0.0, spread=0.01, liq_long_usd=0.0,
                           liq_short_usd=0.0, premium=1e-4, funding=1e-4, oi=1e5))[collect.COLS]
    for day, g in df.groupby(df.minute.str[:10]):
        g.to_csv(path / f"{day}.csv", index=False)
    return idx, c


def test_train_step_and_score(tmp_path, monkeypatch):
    src = tmp_path / "minutes"
    src.mkdir()
    idx, c = write_tape(src)
    for k, v in dict(DIR=str(tmp_path / "out"), LOG=str(tmp_path / "out/log.csv"), CAL=str(tmp_path / "out/cal.csv"),
                     MODEL=str(tmp_path / "m.pkl")).items():
        monkeypatch.setattr(G, k, v)
    t1, t2 = idx[-180], idx[-120]                         # two hours that are both followed by an hour of tape
    text, p = G.step(t1.floor("h"), str(src))             # trains on first use
    assert "ВТОРАЯ МОДЕЛЬ" in text and 0 < p < 1
    text, _ = G.step(t2.floor("h"), str(src))
    log = pd.read_csv(G.LOG)
    assert len(log) == 2 and log.hit.notna().tolist() == [True, False]   # an hour is scored on the next run
    t0 = t1.floor("h") - pd.Timedelta(minutes=1)
    i0 = idx.get_loc(t0)
    assert log.close.iloc[0] == round(c[i0], 10) or abs(log.close.iloc[0] - c[i0]) < 1e-6
    assert bool(log.hit.iloc[0]) == ((log.p_up.iloc[0] >= .5) == (c[i0 + 60] > c[i0]))
