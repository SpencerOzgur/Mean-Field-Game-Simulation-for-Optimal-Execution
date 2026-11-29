# TAQ (WRDS) against Nasdaq ITCH for the reversal check: analysis plan

29 November 2026. **Data-source check, not new evidence.** The question is whether TAQ (millisecond/nanosecond TAQ
on WRDS, library taqmsec) can stand in for Nasdaq ITCH in the reversal statistics, so that a cross-section of
stocks could be run on TAQ. Only the 24 stock-days already analysed are used. This plan is committed before any S3
or S4 is computed from TAQ. The result of the committed check (simrel/reports/reversal_check.md) and of the horizon
sweep (simrel/reports/reversal_horizons.md) is known. Nothing in any existing plan, report, addendum, results file or
checksum file is changed; all outputs are new files.

What was looked at before this plan was written: the column lists of taqmsec.ctm_20190130, complete_nbbo_20190130
and wct_20190130 (describe_table), and for INTC on 2019-01-30 a handful of rows and the counts of trades by
exchange and correction code. No S1 to S4 statistic, no grid of mids and no signing was computed.

## 1. Data

Stock-days: INTC, CSCO, MSFT on 2019-01-30, 2019-03-27, 2019-07-30, 2019-08-30, 2019-10-18, 2019-10-30, 2019-12-30,
2020-01-30 (results/simrel/goal2/reversal_check/real_files.csv).

ITCH: the same 24 files as the committed check (SIMREL_DATA_DIR, default ~/simdata/itch), read by the same code.

TAQ, downloaded with the separate venv ~/venvs/wrds, one stock-day at a time, stored as
data/taq/<SYM>_<YYYY-MM-DD>_{trades,nbbo}.parquet (git-ignored; TAQ is licensed and is never committed):

- Trades: taqmsec.ctm_YYYYMMDD, every row with sym_root = the symbol (all suffixes, all times, all correction codes),
  so that each filter's removals can be counted. Timestamp = time_m plus time_m_nano, as nanoseconds after midnight
  (the SIP timestamp; part_time is kept for reference only).
- NBBO: taqmsec.complete_nbbo_YYYYMMDD (not nbbom_, which omits the periods when a single exchange sets the NBBO),
  every row with sym_root = the symbol. Timestamp as for trades.
- WRDS consolidated trades, taqmsec.wct_YYYYMMDD: its columns are date, time_m, time_m_nano, sym_root, sym_suffix,
  type, ex, tr_scond, size, price, tr_seqnum, qtime, qtime_nano, nbo, nbb, nboqty, nbbqty. It carries the prevailing
  NBBO but **no trade-direction column** (type is 'T' on every INTC row of 2019-01-30). It is therefore not
  downloaded and there is no WRDS cross-check of the signing; the report says so.

Filters, applied in the analysis (not in the download), with the number of rows each removes written to
filters.csv, in this order:

- Trades: sym_suffix is null; tr_corr = '00'; time in [09:30:00, 16:00:00). No sale-condition filter (none was
  specified for this check); the count of rows by sale condition inside 09:45 to 15:45 is recorded for the report.
- NBBO: sym_suffix is null; best_bid > 0 and best_ask > 0; not locked (best_bid = best_ask) and not crossed
  (best_bid > best_ask). Locked and crossed records are dropped and the previous valid record stays in force. The
  share of the 09:45 to 15:45 segment's time during which the NBBO in force is locked or crossed is recorded.

Prices are converted to the ITCH units of the committed check (dollars x 10,000, rounded to an integer; tick = 100).

## 2. Mid and signing

- **Mid (variant C).** NBBO mid. On the 5 s grid from 09:45:00 to 15:45:00 (4,321 points, as grid_quotes builds it)
  the quote in force at a grid time is the last valid NBBO record with timestamp at or before that time.
- **Lee-Ready.** The quote is the last valid NBBO record with timestamp strictly before the trade's timestamp (no
  extra lag: the data are timestamped to the nanosecond at the SIP). Price above the NBBO mid: buyer-initiated;
  below: seller-initiated; at the mid: tick test, using the most recent earlier trade on the filtered consolidated
  tape (all exchanges, in timestamp then tr_seqnum order) whose price differs from this trade's price: higher than
  that price is a buy, lower a sell. A trade with no prevailing valid quote or no earlier differing price is
  unsigned: it counts in volume with signed volume 0; the count is reported.
- Signing is done once, on the consolidated tape. Variant B uses the same signs restricted to Nasdaq trades.
- Nasdaq in TAQ: ex = 'Q' (NASDAQ Stock Market).

## 3. Variants

All three feed simrel/metrics/reversal.py (segment_summary, bin_flows, sell_signal, backtest, parent_qty,
window_gaps, s1, s2, s3, s3_slope) with the same window (09:45 to 15:45), 5 s grid, 30 s bins, 600 s windows,
lot 100 and tick = 100. Only the inputs (bid, ask grid; trades as time in seconds from 09:45 and signed shares)
change.

- **A. ITCH book mid + ITCH true trade sides.** The committed check's segment (reversal_check.day_segment),
  recomputed only to confirm that it reproduces.
- **B. ITCH book mid + TAQ Nasdaq trades (ex = 'Q') signed by Lee-Ready.** Isolates signing error (and any
  difference between the TAQ Nasdaq prints and ITCH executions, measured by the match rate below).
- **C. NBBO mid + all TAQ trades signed by Lee-Ready.** The version a cross-section would use.
- **D (descriptive only, not part of the criterion). NBBO mid + TAQ Nasdaq trades signed by Lee-Ready.** C - B mixes
  two changes (the mid, and Nasdaq-only versus all trades); D separates them: D - B is the mid, C - D the trade
  universe.

Parent quantity: each variant's own, by RV.parent_qty (15% of the mean traded volume per 600 s window, rounded down
to 100 shares), as the cross-section would compute it. C's volume is consolidated, so its Q is larger than A's.
Impact-free, Q matters only through lot rounding. As a sensitivity, C is also run with A's Q (descriptive).

Mid agreement (descriptive): per stock, the share of grid points at which the NBBO mid equals the ITCH book mid, and
the mean absolute difference in bp.

## 4. Reproduction of A (gate)

A is computed by calling reversal_check.real() itself with its output directory redirected to a scratch folder, and
every cell of the resulting real_table.csv is compared with the committed
results/simrel/goal2/reversal_check/real_table.csv (point estimates, intervals, per-day rows). The horizon-sweep
point estimates of the real rows (results/simrel/goal2/reversal_check/horizons.csv: S2, S3_both, S4_lot100_both at
5 to 120 s) are compared too. **If any value differs, the check stops and the report says so before anything else.**

## 5. Statistics and uncertainty

Per stock and variant: S3 slope (bp per unit of signal, sell form) and S4 (P6_signal_reversal minus TWAP, sell,
impact-free, lot 100, in bp), at 30 s; with S1, S2, S4b and the share of windows in which P6 is cheaper as
description. Intervals for each variant alone come from reversal_check.describe (2,000 day resamples, percentile
95%).

**Paired differences.** For each stock, 2,000 bootstrap resamples of its 8 days (with replacement; numpy
default_rng(20261129); one draw shared by all variants and both statistics). In each resample, S3 slope and S4 are
recomputed for A, B, C and D from the drawn days (pooled as in the committed check: S4 = mean over the windows of the
drawn days; S3 = pooled least-squares slope), and the differences B - A, C - A, D - B, C - D are taken. Percentile
95% intervals.

Horizons 5, 10, 30, 60, 120 s (descriptive): the horizon sweep's functions (reversal_horizons.compact and point;
S3 combined signal, S4 lot 100 and lot 1 combined signal), for each variant, and the paired C - A difference with its
day-bootstrap interval. Each variant at a horizon uses that variant's Q.

## 6. Lee-Ready accuracy

TAQ Nasdaq trades (after the filters) are matched one to one to ITCH executions (message types 4 and 5) of the same
stock-day: same price, same size, |TAQ time_m - ITCH timestamp| <= 1 ms; within each (price, size) pair, trades are
matched in time order to the nearest unmatched execution inside the tolerance. Reported per stock (and per day in
lee_ready.csv), over 09:45 to 15:45:

- match rate: matched TAQ Nasdaq trades / TAQ Nasdaq trades, and matched ITCH executions / ITCH executions (by count
  and by shares);
- accuracy: the share of matched trades whose Lee-Ready sign equals the ITCH aggressor side (unsigned counted as
  wrong), by count and by shares, overall and separately for trades signed by the quote rule and by the tick test;
- the share of matched trades that are unsigned.

## 7. Agreement criterion (fixed now)

For each stock: the 95% day-bootstrap interval of the paired difference C - A

- in S4 at 30 s lies within [-0.05, +0.05] bp, and
- in the S3 slope at 30 s lies within [-0.10, +0.10] bp per unit of signal.

**TAQ is judged adequate if all three stocks meet both.** The other horizons are reported descriptively and do not
enter the verdict.

## 8. What each outcome means

- **Adequate** (all three stocks meet both): TAQ can replace ITCH for the cross-section, with NBBO mid and
  Lee-Ready signing as in C.
- **Not adequate,** read with B - A and the mid comparison (D - B and the mid agreement):
  - B - A fails the same bounds but the mid comparison is fine: signing is the problem.
  - C - A fails but B - A passes: the NBBO-versus-Nasdaq mid is (or the trade universe; D separates the two:
    D - B is the mid, C - D the extra exchanges' trades).
  - Both fail: both contribute; the report gives the numbers.
- With eight days per stock the intervals are rough; an interval wider than the bounds counts as failing (the
  criterion asks for agreement to be shown, not for disagreement to be absent).

## 9. Outputs

- Code: simrel/experiments/taq_download.py (runs in ~/venvs/wrds; download only), simrel/experiments/taq_check.py
  (project environment; reads the parquet files).
- Results: results/simrel/goal2/taq_check/summary.csv, by_day.csv, lee_ready.csv, filters.csv, scale.csv (data size
  and wall time per stock-day, download and processing separately, extrapolated to 500 stocks x 250 days).
- Report: simrel/reports/taq_check.md: verdict first, then the A/B/C table per stock, Lee-Ready accuracy, the
  horizon table, the scale estimate, and doubts and deviations.
