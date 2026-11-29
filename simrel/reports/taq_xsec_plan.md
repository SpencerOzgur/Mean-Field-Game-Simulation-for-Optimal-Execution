# TAQ cross-section of order-flow continuation, 2019: plan

Fixed on 2026-11-29, before any new stock's data is pulled. The analysis runs once, after the pull completes, and
follows this plan. Anything not fixed here and done later is reported as a deviation or as exploratory.

**This is estimation, not an equivalence test.** No bound decides "adequate" or "not adequate". The simulated families'
values are comparison points, not hypotheses to accept or reject.

## 1. Question

In the committed reversal check, the three simulated families show a timing gain for P6 over TWAP (S4 below zero) at
30 s, and INTC, CSCO and MSFT show none. Three large Nasdaq stocks are not the market. This study estimates the 30 s
continuation statistics S3 and S4 for a random cross-section of US common stocks in 2019. It asks where each family's
value falls in that cross-section, and how S3 and S4 vary with tick size, spread, volume, volatility and size.

## 2. Universe and sample

- **Source:** CRSP daily (crsp.dsf, crsp.dsenames).
- **Filters at 2018-12-31:**
  - share code 10 or 11 and exchange code 1, 2 or 3, from the dsenames record in force on that date;
  - |prc| > $5 on that date;
  - a market cap, |prc| × shrout, on that date.
- **Listed all of 2019:** a crsp.dsf row with a non-missing price on every 2019 trading day. This uses information
  after 2018-12-31. It is a sample-selection rule: the sample has no delistings, so it is survivor-conditioned.
- **Deciles:** universe members are sorted into ten deciles of market cap at 2018-12-31, using the universe's own
  breakpoints, not NYSE breakpoints.
- **Draw:**
  - `rng = numpy.random.default_rng(20261129)`;
  - for decile 1 (smallest) to 10 in turn, `rng.choice(permnos_of_decile_sorted_ascending, 50, replace=False)`;
  - 500 stocks in total.
- **TAQ link:** wrdsapps_link_crsp_taqm.taqmclink, by permno and date.
  - Each stock-day uses the sym_root and sym_suffix linked on that date. Symbol changes during 2019 are followed.
  - If a permno has several links on one date, the lowest match_lvl wins, then the alphabetically first
    (sym_root, sym_suffix). Every such case is recorded.
  - Every match_lvl is accepted, and the level is recorded.
  - A stock with no link on any 2019 trading day is dropped and recorded. A stock-day without a link is dropped and
    recorded.
  - **Dropped stocks are not replaced.**
- **Pilot:** a pipeline pilot uses 20 universe stocks drawn with `default_rng(7)` and 5 trading days each, from the same
  generator. It may overlap the sample. Its files (data/taq_xsec/pilot/) are used only to time the pipeline; no S3 or
  S4 is computed from them.

## 3. Period and window

- **Days:** all 2019 trading days, excluding the half days 2019-07-03, 2019-11-29 and 2019-12-24. That leaves 249
  days, about 124,500 stock-days.
- **Window:** 09:45 to 15:45, as in the reversal check. This means a 5 s grid with 4,321 points, and 600 s windows for
  S4 (36 per day).
- **Fixed random order:** the pull visits stock-days in the order `default_rng(20261129).permutation` of the list
  sorted by (permno, day). If the pull is cut short, the stock-days on disk are a random subset.

## 4. Variants, signing, mid

All from taqmsec.ctm_YYYYMMDD and taqmsec.complete_nbbo_YYYYMMDD. The computation runs server-side, extending
simrel/experiments/taq_serverside.py; see section 9.

**Tape.** Trades with tr_corr = '00' and the linked sym_root and sym_suffix, from 09:30 to 16:00.

**Signing (Lee-Ready, as in section 8 of taq_check.md).**

- Every trade on the full consolidated tape is signed once. The quote is the last valid NBBO strictly before the trade.
- Above the mid, the trade is a buy (+1); below the mid, a sell (−1).
- At the mid, the tick test applies, against the most recent earlier trade on the full tape at a different price. If
  there is none, the sign is 0.
- A trade with no earlier valid NBBO is unsigned (0).
- The variants below only choose which signed trades enter the bins. The tick test always sees the whole tape.

**Variants.**

- **C-filtered (primary).** Regular-way trades on exchanges:
  - ex ≠ 'D' (FINRA TRF/ADF dropped);
  - the sale condition contains only the characters '@', ' ', 'F' and 'I' (an empty condition counts as regular).
  These are the codes of section 8.2.
- **D.** Nasdaq trades only, ex = 'Q', with no sale-condition filter, as in section 8.1. This is the bridge to the ITCH
  results.
- **C** (all tr_corr = '00' trades) is pulled as well. It is the validated quantity and serves as the pipeline check.
  It is not analysed.

**NBBO.**

- The mid comes from complete_nbbo. A record is valid if best_bid > 0 and best_ask > best_bid, so locked and crossed
  records are excluded.
- The grid quote is the last valid record at or before the grid time.
- Per grid point, the pull also records whether the record in force is invalid: no record yet, a missing or
  non-positive side, locked, or crossed. This flag feeds the data rule only.

## 5. Statistics per stock-day (both variants)

All through simrel/metrics/reversal.py, unchanged:

- `segment_summary` at bin_s = 5, 10, 30, 60 and 120 s, with tick = $0.01;
- `RV.s3` / `s3_slope` for S3;
- `RV.backtest` for S4, sell side, combined signal, `own_flow=False`, lot = 1 (fractional).

Trades enter as 5 s bins of signed shares. Each bin is placed as one trade at the bin's start: since all horizons are
multiples of 5 s from 09:45, `bin_flows` gives the same bins as from the raw trades. Bin volume is the volume of signed
trades, because `bin_flows` uses |signed|.

**Parent quantity.**

- `RV.parent_qty` over all of a stock's valid days, at 30 s, per variant: 15% of the mean 600 s window volume, rounded
  down to 100 shares, at least 100.
- The same Q is used at every horizon.

**Recorded per stock-day and variant.**

- **S3:** the slope (bp per unit signal) and its regression sums at each horizon.
- **S4:** the mean over the day's windows of P6 − TWAP (bp), with the per-window values, at each horizon.
- **Tick size in bp:** 0.01 / (mean valid grid mid) × 10⁴.
- **Mean quoted spread in ticks:** the mean over valid grid points of (ask − bid) / 0.01.
- **Dollar volume:** Σ price × size of the variant's trades in the window.
- **Realized volatility:** √Σ of squared 5-minute log changes of the grid mid (72 intervals), in bp.
- **S3 and S4 by half-hour of day:** twelve half-hours from 09:45. Bins are assigned by start time; each half-hour
  holds three S4 windows.
- **Ticks:** S3 and S4 in ticks are their bp values divided by the stock-day's tick in bp. For pooled stock values,
  each window or bin's value is divided by its own day's tick in bp.

## 6. Data rules (fixed now; every drop reported with its reason)

- **Stock-day drops,** per variant. A stock-day is dropped if:
  - fewer than 50 of the variant's trades fall in the window; or
  - the NBBO in force is invalid (section 4) at more than 5% of the 4,321 grid points; or
  - it has no link; or
  - the pull failed after all retries.
- **Stock drops:** fewer than 100 valid days in the variant.
- **Counts:** stocks and stock-days dropped by reason, overall and by decile.

## 7. Primary quantity

- **Per stock (C-filtered):** the 30 s S4 in ticks, as the mean over all windows of its valid days.
  - 95% percentile interval from a day bootstrap: 2,000 draws, resampling days with replacement, with
    `default_rng([20261129, permno])`.
- **Comparison points:** each simulated family's 30 s S4 at lot 1 in ticks. These are the committed values in
  results/simrel/goal2/reversal_check/horizons.csv (side = simulated, horizon_s = 30, column S4_lot1_both_ticks):

  | family | 30 s S4, lot 1, in ticks [95%] |
  |---|---|
  | agent-mix | −0.1887 [−0.2424, −0.1360] |
  | latent | −0.1376 [−0.2148, −0.0610] |
  | queue-reactive | −0.0326 [−0.0762, −0.0050] |

  The point estimate is the comparison point; the family's own interval is not used in the rule.
- **Reported:** for each family, the share of retained stocks whose S4 interval lies entirely at or below the family's
  point estimate (upper end ≤ point).
  - Overall and by decile.
  - With 95% Wilson intervals on the shares.
  - The denominators are reported.
- **The same table for D,** as secondary.

## 8. Secondary (all reported; none decides anything)

- **Pooled regressions over valid stock-days (C-filtered; D as well).**
  - Dependent variables: the stock-day 30 s S4 in ticks, and the stock-day 30 s S3 slope in ticks.
  - Regressors: relative tick size (bp), mean spread in ticks, log dollar volume, realized volatility (bp), and log
    market cap at 2018-12-31.
  - OLS with standard errors clustered two ways, by stock and by day (Cameron, Gelbach and Miller).
- **Horizon profile:** S3 and S4 in ticks at 5, 10, 30, 60 and 120 s.
  - Per stock with a day bootstrap; pooled by decile as the mean of stock values.
- **Time of day:** S3 slope and S4 in ticks by half-hour, pooled by decile. Descriptive.
- **Significant continuation.**
  - Per stock (C-filtered, 30 s): the one-sided bootstrap p-value of S4 < 0, as p = (1 + #{draws ≥ 0}) / (2,000 + 1).
  - Benjamini-Hochberg at 5% across the retained stocks.
  - Every stock flagged is listed, with decile, tick in bp, spread in ticks and S4.
  - The same is done for D, separately.

## 9. Pipeline

- **Code:** simrel/experiments/taq_xsec_pull.py (in ~/venvs/wrds only) and scripts/run_taq_xsec.sh.
- **Query:** one SQL query per stock-day computes, inside WRDS's PostgreSQL:
  - for each of the 4,320 five-second bins and each of C, C-filtered and D: trades, shares, signed-trade shares,
    signed shares and dollar volume;
  - for each of the 4,321 grid points: the valid NBBO bid and ask and the invalid-quote flag.
  The signing and mid logic is the validated query of taq_check.md section 8.4, unchanged. Only the per-variant sums,
  the extra trade columns and the flag are added.
- **Check before the pull:** on stock-days of the TAQ check already on disk, the extended query must reproduce:
  - the committed server-side output for C exactly;
  - the local computation from raw parquet (taq_check.lee_ready and taq_followup.regular) for C-filtered and D exactly.
  The check compares bins only; no S3 or S4 is computed.
- **Storage:** each stock-day goes to data/taq_xsec/days/<permno>_<YYYYMMDD>.parquet, written atomically (.tmp, then
  rename). Stock-days already on disk are skipped. Failures are retried twice with backoff.
- **Licensing:** all TAQ- and CRSP-derived data stays under data/taq_xsec/, which is git-ignored. Only code, this plan,
  and the per-stock statistics are committed.
- **Parallelism:** 3 connections, unless the pilot shows an error rate above 1%, in which case 1.

## 10. What will be reported

- **Primary:** the section 7 table, overall and by decile, for both variants, with the drops.
- **Secondary:** the section 8 regressions, horizon profile, time of day and BH list.
- **Deviations:** any deviation from this plan, labelled as such.

## 11. Amendment (2026-11-29, after the pipeline pilot, before the full pull)

**Found in the pipeline pilot.** No S3 or S4 was computed, and only trade counts per exchange code were looked at.

- **D used the wrong exchange codes.** In TAQ, Nasdaq's own trades are coded ex = 'Q' for Nasdaq-listed stocks
  (Tape C) and ex = 'T' for NYSE- and AMEX-listed stocks (Tapes A and B).
  - With ex = 'Q' alone, D held no trades in any NYSE-listed pilot stock: 40 of 40 NYSE stock-days had fewer than 50
    trades.
  - **D is now ex ∈ {'Q', 'T'}**, Nasdaq trades in every listed security. This matches the intent of section 4, the
    bridge to ITCH, which covers all Nasdaq executions.
  - No 'T' prints occur in the 24 stock-days of the TAQ check, which are all Nasdaq-listed. So section 8.1's D is
    unchanged.
- **Link tie-break, clarified.** When a permno has several links on one date, the lowest match_lvl wins. Within a
  level, a null sym_suffix sorts first: the common share, not a preferred share with suffix 'PRA'. Then sym_root and
  sym_suffix sort alphabetically.

Nothing else changes.
