# TAQ cross-section of order-flow continuation, 2019: addendum 1 (persistence and response)

Fixed on 2026-12-10, after the pull completed (data/taq_xsec/PULL_COMPLETE, 2026-12-10 01:59:56: 119,196 linked
stock-days, all completed, no permanent failures) and **before any statistic of order flow or returns has been computed
on any cross-section stock-day**. Up to now only data-quality quantities have been looked at: file counts, row counts,
error messages, and the trade counts that the pull logs for each stock-day.

This addendum adds descriptive statistics. It changes nothing in simrel/reports/taq_xsec_plan.md: not the universe,
period, variants, filters, signing, horizons, data rules, seed or primary quantity. **Everything here is secondary to
the plan's primary quantity (section 7). It contains no hypothesis test.**

## 1. Motivation

Real markets combine two properties:

- **Persistent order flow.** The signs of market orders are strongly autocorrelated over long lags (Lillo and Farmer
  2004).
- **Transient impact.** The price response to each trade decays, so returns stay close to unpredictable despite the
  persistent flow (Bouchaud, Gefen, Potters and Wyart 2004).

The simulated families in this project appear to reproduce the persistence without the decay. Their response ratio
R(100)/R(1) in trade time is about 9 to 17 (family medians), against about 2 in INTC, CSCO and MSFT. This addendum
measures both properties on the same cross-section data, so that the continuation statistics S3 and S4 can be read
next to the flow persistence and impact persistence of each stock.

## 2. Data

- **No new data.** The inputs are the 5 s files already pulled (data/taq_xsec/days/).
- **Stock-days and stocks:** those retained by the plan's data rules (section 6), per variant. These are the same
  valid days used for S3 and S4.
- **Variants:** C-filtered is primary; D is secondary.

## 3. Definitions (per stock-day, then per stock)

Notation, for variant v:

- Bins t = 0, ..., 4319 are the 5 s bins from 09:45.
- **eps_t = sign(sv_v[t])**, the sign of the bin's signed shares. It is +1, −1, or 0 when the bin's signed volume is
  zero (including no trades).
- **m_t** is the grid mid at grid point t, the start of bin t: (qb + qa) / 2, with t = 0, ..., 4320.
  - It is valid where both sides are finite and qa > qb, as in simrel/metrics/reversal.py.
  - Elsewhere it is missing.
- tick = $0.01.

Statistics, for lags l ∈ {1, 2, 5, 10, 20, 50} bins (5 s to 250 s). All pairs lie within one day.

- **(a) Sign autocorrelation:**
  C(l) = Σ eps_t · eps_{t+l} / #{t : eps_t ≠ 0 and eps_{t+l} ≠ 0}, over t + l ≤ 4319.
  It is uncentred: the signs are not demeaned.
- **(b) Binned response function, in ticks:**
  R(l) = Σ eps_t · (m_{t+l} − m_t) / tick / #{t : eps_t ≠ 0, m_t and m_{t+l} valid}, over t + l ≤ 4320.
  Bins with eps_t = 0 contribute neither to the numerator nor to the count.
- **(c) Impact persistence:** R(20) / R(1), the ratio of the stock's pooled R(20) and R(1).
  - It is undefined (NaN) when R(1) = 0.
  - A ratio near 0 means the response decays within 100 s; a ratio near or above 1 means it persists or grows.

**Storage and pooling.**

- Each stock-day stores, per variant and lag, the numerators and counts of (a) and (b).
- A stock's value is the ratio of the sums over its valid days.
- The ratio in (c) is formed from those pooled values.

## 4. Intervals

- **Stock-level day bootstrap:** 2,000 draws, resampling the stock's valid days with replacement.
- **Seed:** the day draws are those of the primary quantity for that stock and variant, from
  `default_rng([20261129, permno])`. So the addendum statistics are paired with S3 and S4 draw by draw.
- **Interval:** the 95% percentile interval of each statistic, and of the ratio (c) computed draw by draw.
  - A draw in which R(1) = 0 gives NaN for (c).
  - The NaNs are excluded from the percentiles, and their number is reported.

## 5. Summaries (descriptive)

For each variant, across retained stocks:

- the distribution of C(l), R(l) and R(20)/R(1): median, quartiles, and 10th and 90th percentiles;
- the same by market-cap decile of the plan (median of the stock values per decile);
- the share of stocks whose R(20)/R(1) point estimate exceeds 1, and the share whose interval lies entirely below 1;
  both overall and by decile, with Wilson 95% intervals;
- **the Spearman rank correlation, across stocks, of R(20)/R(1) and C(1) with the stock's 30 s S4 in ticks** (the
  primary quantity's point estimate). This is descriptive: no p-value.

## 6. Simulated families

**What exists locally.**

- The raw passive episodes of the committed reversal check are at results/simrel/goal2/reversal_check/raw/sim_passive.pkl
  (sha256 af18f1dc7fd786f300ebcdc467643736f49a286ad7ecc9439c28fc29601f24e9).
  - They are git-ignored. They were copied unchanged from the working copy on branch paper-figures.
  - There are 480 episodes: 24 markets × 20 seeds, 3,600 s each.
  - Check: recomputing the per-market 30 s S4 from this file reproduces the committed sim_table.csv exactly, for
    R1a_qr_resilient, R2a_am_anchored and XLP_pilot_l01.
- **These files hold only 30 s data.** For each 600 s window they contain the mid at the 20 decisions (every 30 s)
  and the signed flow of the slices before decisions 1 to 19. The flow of each window's last slice is not stored.
  **No 5 s series exists for the simulated episodes, so the 5 s statistics of section 3 cannot be computed on them.**

**A 30 s version of section 3, computed on both sides:**

- **Real.**
  - 30 s bins are sums of six consecutive 5 s bins from 09:45, so there are 720 bins per day.
  - eps_j = sign of the 30 s signed shares.
  - m_j is the grid mid at grid point 6j, for j = 0, ..., 720.
  - Lags l ∈ {1, 2, 5, 10} bins (30 s to 300 s). The summary is R30(10) / R30(1).
- **Simulated.**
  - In each episode, the decision mids of consecutive windows form one 30 s grid of 120 points (0 to 3,570 s).
  - Slice j's signed flow is known for 114 of the 120 slices.
  - eps_j = sign of slice j's signed flow, and m_j = the decision mid at the start of slice j, in ticks (tick = 1 in
    the simulators).
  - A pair enters (a) only if both signs are known, and (b) only if eps_j is known and both mids exist.
- **Families**, as in the committed reversal check (markets.json):
  - queue-reactive: R1a to R1e;
  - agent-mix: R2a to R2e, XLP_pilot_a01, a04, a06, a09, a11, a15 and XRP_pilot_a01 to a03;
  - latent: XLP_pilot_l01, l02 and XRP_pilot_l01 to l03.
- **Family value:** the ratio of sums over all episodes of the family's markets.
- **Family interval:** 2,000 draws, resampling markets and then episodes within each drawn market, with
  `default_rng(20261129)`.
- **Comparison (descriptive):** for each family and statistic, the share of retained stocks whose point estimate lies
  below the family's value.

**Context only, not a test.**

- Trade-time R(100)/R(1) medians from results/simrel/goal2/addendum9/mechanism_validation.csv:
  - queue-reactive 9.2 (9 markets);
  - agent-mix 13.4 (10 markets);
  - held-out latent 17.2 (6 markets);
  - real INTC, CSCO and MSFT: 1.7 to 2.1.
- These lags are counted in trades, not 5 s bins. They are quoted only to place the binned values.

## 7. Output

- **Per-stock CSV**, committed: results/simrel/goal2/taq_xsec/addendum1_stocks.csv. Per stock and variant, it holds
  C(l), R(l) and R(20)/R(1) at 5 s, with intervals, and the 30 s version.
- **Family CSV:** results/simrel/goal2/taq_xsec/addendum1_families.csv.
- **Figure:** fig_xsec_persistence.pdf. It shows C(l) and R(l) (median and interquartile range across stocks; C-filtered
  and D) at 5 s, and the 30 s version against the families.
- **Report:** a section of simrel/reports/taq_xsec.md, after the plan's secondary results.

## 8. Operational change to the pull, recorded here

Plan section 9 says failures are retried twice with backoff. After run 2:

- 568 stock-days had failed. Their causes were a NULL-handling bug on zero-trade days (532), the wrds library's
  interactive reconnect prompt (35) and one network timeout.
- The pull code was fixed (commit d576e34): up to 4 retries with backoff 5, 15, 60 and 300 s, reconnection, and error
  classes.
- The 568 stock-days were then pulled again. All 568 succeeded.

This changes no definition. It is reported as a deviation in the results report.
