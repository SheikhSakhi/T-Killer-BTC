# T-Killer memory

Read this first in every session. Newest entries at the bottom of each section.

## STATUS (rewrite this block whenever the picture changes; last: 2026-12-13)
- Repo: github.com/SheikhSakhi/T-Killer-BTC (local clone /home/user/t-killer-btc in Claude sessions). This file is
  Claude's long-term context. The owner explicitly does not trust session context: always start from this file.
- Server (Oracle, Frankfurt, /opt/tkiller), running since 2026-10-31. Timers: tk-collect (live XAUUSDT tape →
  cache/minutes), tk-live every minute (+ sentinel at minutes 0,10,..,50), tk-hourly :01:30, tk-daily 22:45 (+ nightly
  retrain of sentinel and hourly_gbm), tk-xau 00:05. run.sh git-pulls first: pushed code reaches the server in a minute.
- SENTINEL WAS DEAD 2026-12-09 00:10 → 12-11 22:10 (IndexError every run: flat windows stayed unscored and fell out of
  the 3-day tape). Fixed in 67137e3 with a test; same latent bug fixed in hourly_gbm. VERIFIED 22:20 UTC: server forecast written
  (UP 56% from 3,732.20), no new traceback.
- Models (live record as of 12-11): (1) champion tk/hourly.py online logistic, 24 inputs: 49.0% over 734 h, worse when
  confident (≥55%: 45.6% of 158, not significant). (2) tk/hourly_gbm.py trees: 49.7% over 185 h vs linear 48.6% on the
  same hours. (3) tk/sentinel.py 10-min: 52% of 690 vs majority 47%, repeat 49% (before the crash; ~1σ, unproven).
- WEIGHTS STUDY 12-11 (research/xau_hour_weights.py, results/xau_hour_weights.csv): owner asked to edit the linear
  model's weights. Walk-forward over a year, 6 alternative weight settings: none beats 50% in the 2nd half (all
  49.4–50.0%, SE 0.85 pp). Decision: no weight edit; weights are not the problem, the 16 hourly inputs carry no
  next-hour information. Don't redo this unless new inputs are added.
- EMAIL IS BROKEN: Oracle VM cannot reach Gmail SMTP. Code supports Brevo (HTTPS); waiting for BREVO_API_KEY in
  /opt/tkiller/.env (docs/NEXT_STEPS.md). Until then nothing reaches the owner; everything is in the repo.
- LEAD-LAG DONE 12-13 (research/xau_leadlag.py on 1-min archive, 486k minutes, 2026-01..12): PAXG and XAG do NOT lead
  XAUUSDT (lagged corr ≈ 0). The only stable finding so far: XAUUSDT closes its gap to the gold INDEX price
  (IC +0.023/+0.024 at 1–10 min, ~11σ; still +0.012–0.016 when entering 1–2 min late, so not just bid/ask bounce).
  Too small to trade alone (top-1% gap episodes: +0.03% in 10 min vs 0.08% cost). Added to the sentinel as 3 features
  (gap, gap_chg5, gap_avg5): walk-forward 52.8→53.9% / 52.2→52.6%, ≥60%-conf 53.0→53.6% / 52.0→54.6%, logloss better in
  both halves (research/xau_10min_gap.py). Index prices: Binance REST indexPriceKlines + archive, cache/xau_index_1m.parquet.
  The collector was NOT changed (no restart needed). VERIFIED 21:05 12-13: server retrained at 20:51 with gap
  features (server walk-forward 53.9% 1st half, matches local), forecasts at 20:49/20:59, no errors, minute job not blocked. Next untested: triple-barrier model on the owner's real target
  (+2% before −1% in 1–3 days).
- Owner: long XAUUSDT from 3787 without a stop (11-29). Wants a self-learning model, signals by email, and Claude to
  explain from the repo. Answer with forces/data, not trend.

## Facts established
- 2026-10-21..23: Kronos-small (price-only foundation model) has no 24h edge on BTC: 49.4% direction
  over 180 windows, toy strategy −40.6%; agreement filter made it worse; its band width tracks
  volatility but adds nothing over trailing 7-day vol. Retired.
- 2026-10-24: Universe = SOL, XRP, DOGE, BNB, LINK, AVAX, SUI, ADA (BTC/ETH minimum orders too big
  for 40 USDT; BTC/ETH used as context). Data: 2 years of 5m/1h klines, funding, OI, top-trader L/S.
- 2026-10-24: 228 variants × 8 coins, 274k simulated trades; average variant −0.09R per trade
  (fees and slippage dominate tight stops).
- 2026-10-24: Walk-forward of the daily selection, last 365 days, 1 trade/day max:
  t≥1.0 → 189 trades, −28R; t≥1.5 → 107 trades, −13R; t≥2.0 → 49 trades, +6.4R (t-stat 0.88,
  does not beat the random-sign null). Looser selection loses money; kept t≥2.0.

## Environment gotchas
- api/fapi.binance.com return 451 from US hosts (GitHub Actions, Claude cloud sessions).
  The server in Frankfurt can reach them. data.binance.vision works from anywhere.
- Binance testnet has no /futures/data endpoints; OI and L/S always come from the live public API.
- Conditional orders (STOP_MARKET/TAKE_PROFIT_MARKET) go through /fapi/v1/algoOrder, with a
  fallback to /fapi/v1/order. Not yet verified on the testnet with keys.

## Tried (every idea tested, for the multiple-testing count)
| Date | Idea | Result |
|---|---|---|
| 2026-10-21 | Kronos 24h BTC direction | no edge |
| 2026-10-22 | Kronos agreement ≥80% filter | worse |
| 2026-10-23 | Kronos band as volatility forecast | no better than trailing vol |
| 2026-10-24 | 4 families (orb, squeeze, funding, trend), coarse grid, t≥2.0 guards | +6.4R/yr, not significant |

## Open questions / next ideas
- Liquidation data (needs a websocket collector on the server).
- Session-specific behaviour around funding settlements (08:00/16:00 UTC).
- Better null: compare avg R per trade, not total R, since candidate counts differ.
| 2026-12-13 | Cross-venue lead-lag: PAXG, XAG, index → XAUUSDT, lag corr / gap IC / top-1% trade (+34 tests) | PAXG/XAG no lead; index gap stable but tiny; adopted as sentinel feature (both halves better) |
| 2026-12-11 | Hourly linear weights: L2 0.01/0.1/1/10 refit, sign flip, stable-sign subset (walk-forward) | none beats 50% in 2nd half; no change |
| 2026-10-26 | 10x "safe coin returns to entry within a week" (owner's idea) | rejected: 11–49% of entries liquidated in 7 days, walk-forward −18.4 margins; see results/lev10.md |
| 2026-10-26 | Owner's corridor idea: band ≤9% for 10x; long from bottom third of corridors aged ≥14d, TP at top | promising, not proven: +9–11% of margin per trade in both halves, 8–12% liquidations, n=53, t≈1; shorts lose. results/corridor.md |
| 2026-10-27 | Gold (XAUUSDT 10 mo, PAXGUSDT 19 mo): corridor rule fails (TP at corridor top hit 1 in 21); direction rules: trend (price vs 20-day SMA) is the only one positive in both halves; best non-overlapping: SL 2% / TP 4% / ≤7d, +0.09..0.10R, win 42%, t<1. Mean reversion and momentum lose. | weak, unproven |
| 2026-10-27 | Gold direction factors: trend 10/20/50/100, real yields, dollar, COT, weekend fade (~15 rules) | kept vote(trend20, trend50, dollar20 lag 9d): +0.27/+0.33R PAXG, +0.19/+0.19R XAU; yields, COT, weekend: no. tk/xau.py uses it. Stooq resets automated requests: don't use. FRED broad dollar is published weekly: lag it. |
| 2026-10-28 | Mirror level (owner's friend): retest of a former 12h-pivot high from above → long (or low from below → short), XAU+PAXG | long side lost: −0.16R (2% stop) / −0.28R (stop under level), 194 trades; short ≈ 0. Not added. |
| 2026-10-28 | Friend's mirror-level scalp on gold: TP 0.5–0.6%, SL 0.5/1/2%, 48h max, maker or taker fees, XAU+PAXG, 488 trades | negative in every variant: −0.06..−0.21% of position per trade; win rate 44–70%; best case (maker, short with the trend vote, SL 1%) ≈ −0.02%. |
| 2026-10-29 | XAU rule: market entry vs limit entry 0.3/0.5/0.7% better, valid 24h (unfilled = no trade), 169 signals | 0.3% limit slightly better in both halves (+0.25/+0.12R vs +0.20/+0.11R, fills 72%); 0.5–0.7% worse (missed winners). Added as the suggested entry. Winners typically go 0.75% against first (56% of winners ≥0.7%). |
| 2026-10-29 | Gold 1-day signals: 7 direction rules (vote3, trend20/50, 1-day momentum/reversal, Asia-session direction, hourly RSI reversal) × entry 00:00/07:00 UTC × 9 stop/target pairs, 24h exit, 0.08% costs | 0 of 117 combinations positive in both halves; best pooled ≈ 0. No 1-day edge found; owner told. |
| 2026-10-29 | XAU order flow (owner's request): 23 features (taker flow, book depth imbalance ±0.2–5%, OI, L/S ratios, premium, funding), 46 IC tests + walk-forward ridge + book-imbalance trading rules | book imbalance ±5% IC +0.21/+0.21 at 24h (only strong one), but as a trade +0.2..0.6R in 1st half, −0.1..−0.2R in 2nd; combined model = coin flip. Not adopted. results/xau_flow.md |
| 2026-10-29 | Hourly predict→check→learn loop (owner's idea), replayed on 6,015 hours (Feb–Oct 2026), 23 order-flow features: ridge on all past / last 30d, 50-nearest "similar situations", repeat last hour | hit rate 50.7 / 50.7 / 52.0 / 48.0% — INVALID, see the 2026-10-29 lookahead entry below. No learning curve over months. 2-day windows range 33–67%: two days cannot tell skill from luck. Fixed zero-OI rows in xau_flow.py. |
| 2026-10-29 | AUDIT of order-flow data (owner asked "is the data right?") | Found: (1) LOOKAHEAD — metrics (OI, L/S) were shifted −1h, so each hour saw the value from 55 min into the predicted hour; (2) last ~42 price hours came from testnet (synthetic volume); (3) October funding stale. Fixed all three; added tests/test_xau_flow_leak.py (corrupts the future, features before must not change; verified it fails on the old code). Clean rerun: hourly "similar situations" 52.0% → **50.3% (coin)**; ridge 49.6%; only "opposite of last hour" 51.7% (z 2.7, untradeable after costs). 24h single-feature ICs unchanged (book imbalance ±5% +0.21/+0.21). |
| 2026-10-29 | tk/hourly.py: hourly forecast → check → online-logistic learning with a frozen copy as control, emailed hourly; replay 600 h | learning 47.6–50.4%, frozen 49–51% for L2 0.001…1.0; confident calls (≥55%) not better. Kept L2=1.0 so stated confidence (~52%) matches reality. Book depth logged live for later. |
| 2026-10-29 | Hourly email redesigned with the owner: forecast first, then what moved the price last hour (live minute data), what the model learned, score. Added tk/collect.py (websocket: trades, top-20 book, liquidations, mark price; REST OI; one row per minute in cache/minutes) and 8 live features that join the model after 48 live hours. | built, tested on synthetic streams; not yet run against the live websocket (US hosts are blocked) |

## 2026-11-11
- Server live since ~2026-10-31, but the hourly learner never finished a cycle: 11 days of commits hold only
  data/hourly/book.csv, no log.csv/model.json. Offline the full path (load, cycle x5, save) works, so the failure is
  server-only (live REST or Gmail). Not visible from here: no server logs in the repo.
- Fix: every failure now goes to data/hourly/errors.log (committed by run.sh); a failed live endpoint leaves its column
  missing instead of killing the hour; an email failure no longer stops save(); klines limit 1000 + combine_first so a
  gap between the archive copy and now is filled without wiping archive OI/ratios. Tests added.
- XAU daily rule live record (archive prices): 10-27 short +2R (target 10-30), 11-01/11-03/11-05 shorts stopped (-3R),
  11-06 short still open. Net -1R before fees.
- 06:01 run with the fix: log.csv and model.json saved for the first time. errors.log showed the real cause:
  `email failed: SMTPServerDisconnected('Connection unexpectedly closed')` on smtp.gmail.com:465 from the Oracle VM.
  So no hourly email ever arrived, and the daily XAU email probably failed too (notify.send swallows errors).
  Fix: notify.email falls back to 587 + STARTTLS; an auth error is raised at once (other port won't help).
- 07:01: second server-only bug: log.csv reloaded with an all-NaN `hit` column comes back float64, and pandas 3
  refuses to write a bool into it (TypeError). Tests never round-tripped the log through CSV. Fix: hits stored as
  1.0/0.0; test_log_survives_a_round_trip_through_csv reproduces the server error on the old code.
  Gmail 587 fallback still unverified (07:01 crashed before the email).
- 08:01: hour completed end to end (no crash). Email failed on BOTH 465 and 587 with an immediate
  "Connection unexpectedly closed": outbound SMTP from the Oracle VM is cut. Added notify.brevo (HTTPS API,
  api.brevo.com, free 300/day); used when BREVO_API_KEY is in /opt/tkiller/.env. Owner must add the key on the server.

## 2026-11-27
- Owner is LONG from 3787, no stop; did not take the trend-rule shorts. Wants signals from market forces, not trend.
- Re-ran research/xau_flow.py IC table (n≈350 daily, ~1 year): only book_imb_5.0 (bid vs ask depth within 5%) is
  clearly stable at 24h (IC +0.22 / +0.13). Top quintile (>0.21) → 64% up days, +0.25% avg; other quintiles ~flat.
  It was top-quintile 11-20..11-22 right before the bounce 3549→3637. On 11-26 it was 0.06 (neutral).
  Weak/contrarian: top-trader L/S z (−0.09/−0.06). Everything else unstable. 23 features × 2 horizons tested.
- Hourly learner live record: 394 scored hours, 50.3% (frozen 49.0%, opposite-last-hour 48.5%); 651 live minute hours
  in the model. Collector works. Minute files now copied to data/hourly/minutes each hour (sync_minutes) so the
  owner's hypothesis (intra-hour dynamics: absorption, liquidation cascades, walls) can be tested on real tape.
- 19:45 live-tape test (research/xau_tape.py, results/xau_tape_ic.csv): 651 hours of collector minutes
  (2026-10-31..11-27). 10 intra-hour ideas × 2 horizons = 20 tests (flow, flow_last15, absorb, big, liq, book5_end,
  book20_avg, book_chg, oi_price, prem_chg → next 1h, 4h). None stable (sign kept in both halves and |IC| ≥ 2 SE).
  Closest: book_chg at 1h, −0.066/−0.058 (same sign, too small). 4h has n=162, so only |IC| ≳ 0.15 is detectable.
  Re-run when the tape is 3+ months. Collector quirk: a late trade can write a second row for the same minute;
  aggregate by minute when reading.
  Tried: +20 (tape ideas). Running count must include these.
- 2026-11-27 research/xau_10min.py: 34 tape features per minute, HistGradientBoosting, walk-forward by day,
  next-10-min direction: hit 52.3%/51.7% by half = base rate (47.8% of windows were up); avg gain ≈ 0, −0.08% after
  cost. Big-move targets (≥0.15%, ≥0.30% up/down): top-2% scores have 2–4x base precision in both halves but avg
  gain in the named direction is negative → it predicts volatility, not side. Tried: +6 (direction, 4 big-move).

## 2026-11-29
- Owner rejects trend talk ("каждый дурак может сказать"): answer XAU questions with the forces from
  data/hourly/latest.md (flow, book, big trades, liquidations, OI, crowd, premium) plus the honest score; the tk.xau
  rule output is still relayed when he asks "анализ по золоту" (CLAUDE.md), but lead with forces when he asks "что по данным".
- Hourly model at 442 updates: 50.7% all time, frozen copy 49.8%, learning effect +0.9 pp (95% −6.6…+8.4): unproven.
- XAU rule open paper trade: short 3668.04 from 11-28 (stop 3741.40, TP 3521.32). Real price 3674.07 matched testnet.
- Owner asked again how to get signals by email. Steps written to docs/NEXT_STEPS.md (Brevo signup → tech runs
  deploy/add_sentinel.sh). Blocking item: owner/tech action, nothing left to code for email.

## 2026-12-03
- Server still running (hourly, daily commits). Email still failing every hour; sentinel still NOT installed
  (data/sentinel has only .gitkeep) → owner/tech have not run deploy/add_sentinel.sh.
- Hourly model at 543 updates: 49.2% all time, last 24 h 42%, frozen copy 49.9%, "opposite last hour" 49.5%;
  learning effect −0.7 pp (95% −7.5…+6.0). The online logistic model has no edge after ~3 weeks of honest scoring.
- 23:00–00:00 forecast: UP 52.6% (big trades net +6.9%, book +0.13 vs 24h move +2.1%, crowd short −1.9σ).
- Owner asked whether the model "understood" the 22:00 hour (forecast down, +0.10% on aggressive buying). Explained:
  one SGD step + 168h replay, L2 1.0 → tiny weight moves; flow moves price in the same minute (+0.47) but leads the
  next minute at −0.13, so it explains, not predicts; linear model cannot learn combinations (big buys × crowd short).
  Proposed: hourly GBM challenger (combinations, walk-forward, champion/challenger) like the sentinel.
- 2026-12-04 research/xau_hour_gbm.py (GBM on per-minute tape features, label next 60 min, walk-forward, 649 scored
  hours): 53.1%/49.5% by half vs majority 53.7%/51.1% → no skill; conf ≥60% → 50.6%. Tried +1.
  At 01:00 it said DOWN 59.9% (OI +0.84%/h at the top of the hour range, flow mildly buy), linear model UP 50.3%.
- Next idea to test (not yet tried): lead-lag across venues — does PAXGUSDT / XAGUSDT / spot index move first and
  XAUUSDT follow within minutes? Needs the collector to add those streams.
- 2026-12-04 built tk/hourly_gbm.py + tests/test_hourly_gbm.py, wired into hourly.cycle (section 5), run.sh changes
  above. First live forecast will appear after the server's next pull (model trains on first use, ~1 min).
- 2026-12-04 05:12 deploy verified on the server (no visit needed). First live: hourly linear DOWN 54.8%, trees UP 53.6%
  for 05:00–06:00 (long liquidations in the last 15 min at the 99th percentile; price 3,745 → 3,680 overnight).

## 2026-12-11
- Owner: "подтяни данные с сервера, проверь обучение, изучи веса, отредактируй веса модели".
- Found sentinel crashing every 10 min since 12-09 00:10 (421 tracebacks): score() re-scored zero-move rows forever;
  once older than the 3-day tape, c[:t] was empty. Fix + tests/test_sentinel.py regression (fails on old code).
- Linear weights after 734 updates: all archive weights negative, biggest ret1 −0.056, vol24 −0.049, ret4 −0.044,
  top_ls_z −0.032 (mean reversion + contrarian crowd); live: lf_big −0.026, lf_book5_chg +0.023, lf_spread +0.021.
  L2 1.0 keeps |w| < 0.06 → p stays 0.44–0.56.
- Weight study (walk-forward, weekly refit, 8355 h): frozen 52.9%/51.0% (1st half in-sample), live 51.5%/50.0%,
  l2 0.01/0.1/1/10 49.7–50.4%/49.4–49.9%, flip 48.6%/50.0%, stable-sign subset 50.0%/50.0%, majority 50.0%/49.1%.
  No setting beats the others outside noise → weights unchanged.
- 22:28 verified on the server: sentinel 22:19 forecast logged, stuck 12-08 23:59 row scored, errors.log clean.

## 2026-12-13
- Owner: "Делай" (lead-lag test). Ran it on the archive instead of waiting weeks for collector streams.
  PAXG/XAG: no lead at 1 min (lag 1–3 corr |r| ≤ 0.015, unstable). Index gap: stable mean reversion, tiny.
  Episode check (threshold from 1st half, events ≥60 min apart): extreme gaps not tradable (1st half negative).
- Adopted the gap into tk/sentinel.py (features(m, index)); step() retrains once if the model lacks gap columns.
  hourly_gbm unchanged (calls features without index). Tests: 34 pass.
  Tried: +9 (A lag corr 3 src) +12 (B gap IC) +9 (C top-1%) +3 (skip-1/2 and episode checks) +1 (sentinel+gap) = +34.
- 21:05 verified on the server: calibration.csv rewritten 20:51 with the gap model, 20:59 forecast DOWN 58%, errors.log clean.

## 2026-12-17
- 01:30 status check for the owner: server alive (commits every 10 min), no crashes in sentinel/hourly_gbm/hourly; only
  email fails (74 times 12-14..17, no Brevo key). Price 3,663–3,672 (12-13: 3,734).
- Live scores: linear 49.7% of 857 h (frozen 50.1%); trees 49% of 306 h (linear 51% same hours); sentinel since the gap
  features (12-13 20:49): 53.2% of 457 vs majority 52.7%, repeat 48.8% → no edge over majority live yet;
  ≥55% conf 51.9% of 135 vs majority 54.1%. Last 6 h 36% of 36. Daily: no trade 12-17 (no variant passed guards).
- 23:40 owner sent 4 TradingView screenshots of ~2% day-long swings and asked what the bots said. Turns (UTC, minute data):
  top 12-14 00:19 3751.1 → bottom 12-14 23:34 3659.5 (−2.44%) → top 12-15 18:15 3731.3 (+1.96%) → bottom 12-16 16:35
  3620.4 (−2.97%) → top 12-17 18:26 3724.5 (+2.88%).
  Bots: sentinel/linear/trees never above 60–70% and mostly against the up-moves (sentinel said DOWN 71–79% of the time
  during both up-moves). Only the tk.xau daily rule caught one: SHORT 12-14 00:05 at 3749.17, 14 min before the top
  (stop 3824.15, TP 3599.20, still open). No signal for the other three.
  Anecdote (n=5, NOT tested): bottoms came after long-liquidation cascades (1.65M$ over 6 h before 12-14; 1.47M$ in the
  last hour before 12-16; typical hour 0, p90 77k) plus heavy big-trade selling in the last hour; tops came after a
  +0.4–0.7% last-hour spike with short liquidations and FALLING OI (−0.5…−2.2%) = short squeeze, not new longs.
  Hypothesis to test next (owner's real target): "forced-closing exhaustion" (liquidations/OI drop + spike) → reversal
  over 1 day. OI 5-min archive exists for a year; liquidations only since 10-31 (collector).
