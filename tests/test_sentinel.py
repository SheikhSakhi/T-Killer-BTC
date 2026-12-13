import numpy as np
import pandas as pd

from tk import sentinel as S


def tape(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-11-01", periods=n, freq="1min")
    c = 3600 * np.exp(np.cumsum(rng.normal(0, 3e-4, n)))
    return pd.DataFrame(dict(open=c, high=c, low=c, close=c, buy=rng.uniform(1e5, 1e6, n), sell=rng.uniform(1e5, 1e6, n),
                             big_buy=0.0, big_sell=0.0, liq_long=0.0, liq_short=0.0, b5=rng.normal(0, .2, n),
                             b20=rng.normal(0, .2, n), b5_end=rng.normal(0, .2, n), prem=1e-4, oi=1e5), index=idx)


def test_features_do_not_see_the_future():
    m = tape()
    X1, _ = S.features(m)
    m2 = m.copy()
    m2.iloc[2000:] *= 3                     # corrupt everything after minute 2000
    X2, y2 = S.features(m2)
    cut = m.index[1999]
    pd.testing.assert_frame_equal(X1.loc[:cut], X2.loc[:cut])
    assert y2.loc[m.index[1995]] != _.loc[m.index[1995]]     # only the label looks ahead


def test_score_fills_outcomes_after_ten_minutes():
    m = tape()
    t = m.index[100]
    log = pd.DataFrame([dict(time=str(t), close=m.close.iloc[100], p_up=0.6, side=1, conf=0.1, base_repeat=-1,
                             base_majority=1)], columns=S.LOG_COLS)
    log = S.score(log, m)
    up = m.close.iloc[110] > m.close.iloc[100]
    assert log.hit.iloc[0] == float(up) and log.hit_repeat.iloc[0] == float(not up)


def test_no_alert_without_proof():
    cal = pd.DataFrame([dict(half=h, conf_from=b, n=500, hit=0.62, majority=0.52) for h in ("1st", "2nd", "all")
                        for b in S.BUCKETS])
    log = pd.DataFrame(dict(conf=[0.12] * 150, hit=[1.0] * 90 + [0.0] * 60, hit_majority=[1.0] * 75 + [0.0] * 75))
    assert S.proven(cal, log, 0.12)                       # 60% live vs 50% majority, proven out of sample
    assert not S.proven(cal, log.head(50), 0.12)          # too few live forecasts
    assert not S.proven(cal, log, 0.02)                   # lowest confidence level never alerts
    weak = cal.assign(hit=0.53)
    assert not S.proven(weak, log, 0.12)                  # not proven out of sample


def test_zero_move_row_older_than_tape_does_not_crash():
    """Server bug 2026-12-09: a flat 10-minute window kept hit=NaN, fell out of the 3-day tape and crashed every run."""
    idx = pd.date_range("2026-12-09 00:00", periods=30, freq="1min")
    m = pd.DataFrame({"close": np.linspace(100, 101, 30)}, index=idx)
    log = pd.DataFrame([dict(time="2026-12-06 04:59:00", close=100.0, p_up=0.6, side=1, conf=0.1, base_repeat=1,
                             base_majority=1, close_after=100.0, move=0.0, hit=np.nan, hit_repeat=np.nan,
                             hit_majority=np.nan),
                        dict(time="2026-12-09 00:05:00", close=100.0, p_up=0.6, side=1, conf=0.1, base_repeat=1,
                             base_majority=1, close_after=np.nan, move=np.nan, hit=np.nan, hit_repeat=np.nan,
                             hit_majority=np.nan)])
    out = S.score(log, m)
    assert np.isnan(out.at[0, "hit"]) and out.at[0, "move"] == 0.0
    assert out.at[1, "hit"] == 1.0


def test_gap_features_use_only_the_past_and_point_back_to_the_index():
    idx = pd.date_range("2026-12-01", periods=300, freq="1min")
    index = pd.Series(100.0, index=idx)
    close = pd.Series(100.1, index=idx)            # steady premium: no fresh gap
    close.iloc[200] = 99.9                          # XAU dips below where the index says it should be
    g = S.gap_features(index, close)
    assert abs(g["gap"].iloc[150]) < 1e-9
    assert g["gap"].iloc[200] > 0.001               # positive gap = XAU expected to come back up
    changed = close.copy()
    changed.iloc[250:] = 120.0                      # the future must not change earlier rows
    assert np.allclose(S.gap_features(index, changed)["gap"].iloc[:250], g["gap"].iloc[:250], equal_nan=True)


def test_features_with_index_add_gap_columns_and_without_keep_old_set():
    m = tape()
    X0, _ = S.features(m)
    X1, _ = S.features(m, pd.Series(m["close"].values * 0.999, index=m.index))
    assert not set(S.GAP_COLS) & set(X0.columns)
    assert set(S.GAP_COLS) <= set(X1.columns) and list(X1.columns[:len(X0.columns)]) == list(X0.columns)
