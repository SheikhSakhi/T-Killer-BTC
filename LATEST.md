# T-Killer: daily dashboard

_Updated 2026-12-08 22:45 UTC · mode paper_

## Plan for 2026-12-09

| # | Coin | Strategy | Session | Train trades | Train avg R | t | Last 30d avg R |
|---|---|---|---|---|---|---|---|
| 1 | SUIUSDT | trend-204 (trend) | europe | 34 | +0.39 | 2.64 | +0.24 |
| 2 | SUIUSDT | trend-206 (trend) | europe | 34 | +0.67 | 2.15 | +0.33 |

The bot trades the first of these whose signal fires; one trade per day.

## How the selection procedure itself has done (out of sample, 1% risk per trade)

- last 90 days: 34 trades, win 44%, avg -0.09R, total -3.1R, max drawdown -11.1%
- last 365 days: 60 trades, win 53%, avg +0.04R, total +2.6R, max drawdown -11.1%

## Live results

- No closed trades yet.

> Not financial advice. Small-stake experiment; the guards and limits are in `tk/config.py`.
