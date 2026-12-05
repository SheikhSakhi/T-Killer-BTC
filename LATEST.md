# T-Killer: daily dashboard

_Updated 2026-12-05 22:45 UTC · mode paper_

## Plan for 2026-12-06

| # | Coin | Strategy | Session | Train trades | Train avg R | t | Last 30d avg R |
|---|---|---|---|---|---|---|---|
| 1 | SUIUSDT | trend-204 (trend) | europe | 33 | +0.43 | 3.0 | +0.08 |
| 2 | SUIUSDT | trend-206 (trend) | europe | 33 | +0.72 | 2.29 | +0.33 |

The bot trades the first of these whose signal fires; one trade per day.

## How the selection procedure itself has done (out of sample, 1% risk per trade)

- last 90 days: 35 trades, win 43%, avg -0.12R, total -4.3R, max drawdown -11.1%
- last 365 days: 59 trades, win 53%, avg +0.03R, total +1.7R, max drawdown -11.1%

## Live results

- No closed trades yet.

> Not financial advice. Small-stake experiment; the guards and limits are in `tk/config.py`.
