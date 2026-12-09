# T-Killer: daily dashboard

_Updated 2026-12-09 22:45 UTC · mode paper_

## Plan for 2026-12-10

| # | Coin | Strategy | Session | Train trades | Train avg R | t | Last 30d avg R |
|---|---|---|---|---|---|---|---|
| 1 | SUIUSDT | trend-204 (trend) | europe | 35 | +0.40 | 2.8 | +0.18 |
| 2 | SUIUSDT | trend-206 (trend) | europe | 35 | +0.62 | 2.02 | +0.45 |

The bot trades the first of these whose signal fires; one trade per day.

## How the selection procedure itself has done (out of sample, 1% risk per trade)

- last 90 days: 33 trades, win 42%, avg -0.12R, total -4.0R, max drawdown -11.1%
- last 365 days: 60 trades, win 53%, avg +0.04R, total +2.6R, max drawdown -11.1%

## Live results

- No closed trades yet.

> Not financial advice. Small-stake experiment; the guards and limits are in `tk/config.py`.
