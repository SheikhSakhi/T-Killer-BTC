# T-Killer: daily dashboard

_Updated 2026-12-04 22:45 UTC · mode paper_

## Plan for 2026-12-05

| # | Coin | Strategy | Session | Train trades | Train avg R | t | Last 30d avg R |
|---|---|---|---|---|---|---|---|
| 1 | SUIUSDT | trend-206 (trend) | europe | 32 | +0.78 | 2.44 | +0.24 |
| 2 | SUIUSDT | trend-208 (trend) | europe | 31 | +0.45 | 2.1 | +0.12 |

The bot trades the first of these whose signal fires; one trade per day.

## How the selection procedure itself has done (out of sample, 1% risk per trade)

- last 90 days: 35 trades, win 46%, avg -0.12R, total -4.1R, max drawdown -11.1%
- last 365 days: 58 trades, win 53%, avg +0.03R, total +1.8R, max drawdown -11.1%

## Live results

- No closed trades yet.

> Not financial advice. Small-stake experiment; the guards and limits are in `tk/config.py`.
