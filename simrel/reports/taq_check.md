# TAQ (WRDS) against Nasdaq ITCH for the reversal check: report

29 November 2026. Data-source check, not new evidence. Plan: simrel/reports/taq_check_plan.md (commit 15b21a4,
committed before any S3 or S4 was computed from TAQ). Code: simrel/experiments/taq_download.py (WRDS venv,
download only), simrel/experiments/taq_check.py (project environment). Results: results/simrel/goal2/taq_check/.
The 24 stock-days of the committed reversal check (INTC, CSCO, MSFT; eight days each); no new stocks or days. TAQ
files are in data/taq/ (git-ignored, not committed).

## 0. Reproduction gate: passed

- reversal_check.real(), run as is with its output redirected to a temporary folder, reproduces every one of the
  945 cells of the committed results/simrel/goal2/reversal_check/real_table.csv exactly
  (`taq_check.py reproduce`).
- Variant A as computed inside the TAQ check (reversal_check.day_segment, describe() with the committed generator)
  matches the committed 32 pooled statistics of each stock exactly. The horizon-sweep point estimates of the real
  rows match horizons.csv exactly (S2, S3, and S4 at lot 100 and lot 1, at 5 to 120 s).
- Exact comparison with a committed CSV needs `pd.read_csv(..., float_precision="round_trip")`. Pandas' default
  parser differs in the last digits for 214 cells of real_table.csv itself. The first in-run comparison used the
  default parser and failed for that reason only.

## 1. Verdict against the fixed criterion: **not adequate**

The criterion: for each stock, the 95% paired day-bootstrap interval of C − A must lie within [−0.05, +0.05] bp for
S4 at 30 s, and within [−0.10, +0.10] bp per unit of signal for the S3 slope. All three stocks must meet both.

| stock | S3 slope C − A [95%] | within ±0.10 | S4 C − A [95%] (bp) | within ±0.05 |
|---|---|---|---|---|
| INTC | −0.017 [−0.084, +0.047] | yes | +0.022 [−0.007, +0.050] | yes (upper end 0.0498) |
| CSCO | +0.030 [−0.059, +0.134] | **no** | −0.017 [−0.037, +0.005] | yes |
| MSFT | −0.035 [−0.077, +0.007] | yes | +0.022 [−0.011, +0.058] | **no** |

INTC meets both bounds, with its S4 interval ending just inside the bound. CSCO fails on S3 and MSFT fails on S4,
so TAQ as in variant C is **not shown adequate** to replace ITCH for the cross-section under this criterion.

How to read this, without changing the verdict:

- **No difference is significant.** All C − A point estimates are small (|ΔS3| ≤ 0.035, |ΔS4| ≤ 0.022 bp), and
  every C − A interval contains zero. The failures come from interval width with eight days. As the plan fixed in
  advance (section 8), an interval wider than the bounds counts as failing.
- **The substantive reading of the reversal check is the same under A, B and C.** No stock shows an impact-free
  gain: every S4 interval contains zero. The S3 slope has the same sign as A in every stock (INTC and CSCO
  negative, MSFT positive), and no S3 interval excludes zero.

**Where the difference comes from** (plan, section 8):

- B − A passes both bounds in all three stocks, so **signing is not the problem**. This holds even though Lee-Ready
  signs only 87 to 89% of Nasdaq trades correctly (section 3).
- C fails while B passes, so the cause is the mid or the trade universe. D separates the two:
  - D − B, the NBBO mid instead of the ITCH book mid with the same Nasdaq trades, is tight and inside the bounds
    everywhere: S3 within [−0.031, +0.006] and S4 within [−0.010, +0.021] in every stock. **The mid is not the
    problem.**
  - C − D, adding the non-Nasdaq trades (about 76% of segment volume), carries the width. CSCO's S3 failure is in
    this step: C − D = +0.019 [−0.061, +0.106].
  - MSFT's S4 failure is not attributable to one step. D − B (+0.010 [−0.000, +0.021]) and C − D
    (+0.008 [−0.001, +0.017]) each pass and push the same way.
  - C also uses its own, about four times larger, parent size. With A's Q (C_qA, descriptive), MSFT's S4 is −0.007
    instead of +0.002, against A's −0.020, so part of MSFT's C − A in S4 is lot rounding.
- In short: **consolidated flow is a different signal from Nasdaq-only flow.** Eight days are not enough to show
  that the two give the same statistics within the bounds. The NBBO mid and the Lee-Ready signing are each adequate
  on their own.

## 2. A / B / C (and D) per stock, 30 s

Intervals: describe() of the committed check (2,000 day resamples, the committed generator), so A's intervals are
the committed ones. Q is each variant's own (15% of the mean traded volume per 600 s window).

| stock | variant | Q | S3 slope [95%] | S4 bp [95%] | S2 | share P6 cheaper |
|---|---|---|---|---|---|---|
| INTC | A ITCH mid + true sides | 12,600 | −0.112 [−0.288, +0.062] | −0.033 [−0.106, +0.050] | −0.029 | 0.385 |
| INTC | B ITCH mid + TAQ Nasdaq, LR | 12,600 | −0.118 [−0.292, +0.061] | −0.019 [−0.079, +0.046] | −0.029 | 0.389 |
| INTC | C NBBO mid + all TAQ, LR | 48,300 | −0.129 [−0.324, +0.066] | −0.011 [−0.070, +0.064] | −0.028 | 0.385 |
| INTC | D NBBO mid + TAQ Nasdaq, LR | 12,600 | −0.123 [−0.301, +0.059] | −0.021 [−0.087, +0.050] | −0.028 | 0.382 |
| CSCO | A | 9,100 | −0.048 [−0.191, +0.156] | +0.031 [−0.055, +0.119] | −0.022 | 0.358 |
| CSCO | B | 9,100 | −0.028 [−0.203, +0.200] | +0.010 [−0.099, +0.122] | −0.022 | 0.354 |
| CSCO | C | 40,800 | −0.018 [−0.242, +0.292] | +0.013 [−0.069, +0.095] | −0.024 | 0.385 |
| CSCO | D | 9,100 | −0.037 [−0.217, +0.190] | +0.019 [−0.088, +0.129] | −0.024 | 0.354 |
| MSFT | A | 18,000 | +0.102 [−0.117, +0.371] | −0.020 [−0.064, +0.023] | +0.000 | 0.406 |
| MSFT | B | 18,000 | +0.082 [−0.150, +0.352] | −0.016 [−0.042, +0.010] | +0.000 | 0.431 |
| MSFT | C | 76,600 | +0.067 [−0.169, +0.352] | +0.002 [−0.029, +0.031] | −0.004 | 0.420 |
| MSFT | D | 18,000 | +0.069 [−0.152, +0.334] | −0.006 [−0.036, +0.019] | −0.004 | 0.431 |

Paired differences (2,000 shared day resamples per stock; default_rng(20261129)):

| stock | diff | S3 slope [95%] | S4 bp [95%] |
|---|---|---|---|
| INTC | B − A | −0.006 [−0.027, +0.020] | +0.014 [−0.015, +0.041] |
| INTC | D − B (mid) | −0.005 [−0.012, +0.001] | −0.002 [−0.010, +0.004] |
| INTC | C − D (trade universe) | −0.007 [−0.056, +0.039] | +0.010 [−0.030, +0.046] |
| CSCO | B − A | +0.020 [−0.015, +0.052] | −0.021 [−0.048, +0.009] |
| CSCO | D − B | −0.009 [−0.018, −0.000] | +0.009 [+0.001, +0.019] |
| CSCO | C − D | +0.019 [−0.061, +0.106] | −0.006 [−0.046, +0.035] |
| MSFT | B − A | −0.020 [−0.045, +0.004] | +0.004 [−0.026, +0.038] |
| MSFT | D − B | −0.013 [−0.031, +0.006] | +0.010 [−0.000, +0.021] |
| MSFT | C − D | −0.002 [−0.045, +0.040] | +0.008 [−0.001, +0.017] |

**Mid agreement** on the 5 s grid (4,321 points per day):

| stock | NBBO mid = ITCH book mid | mean absolute difference |
|---|---|---|
| INTC | 98.9% of points | 0.011 bp |
| CSCO | 99.0% of points | 0.011 bp |
| MSFT | 85.9% of points | 0.052 bp |

MSFT agrees less often because the NBBO is narrower than Nasdaq's own book more often: mean spread 1.19 ticks
against 1.27 ticks.

Per-day values for every variant are in by_day.csv.

## 3. Lee-Ready accuracy (lee_ready.csv)

TAQ Nasdaq trades (ex = 'Q') in 09:45 to 15:45 were matched one to one to ITCH executions (types 4 and 5). A match
needs the same price, the same size and |time_m − ITCH time| ≤ 1 ms.

| stock | match rate, TAQ trades | match rate, ITCH executions | accuracy (count) | accuracy (shares) | quote rule | tick test | share tick-tested | median \|dt\| |
|---|---|---|---|---|---|---|---|---|
| INTC | 99.95% | 99.78% | 88.9% | 89.5% | 90.9% | 67.4% | 8.5% | 28 µs |
| CSCO | 99.80% | 99.68% | 87.1% | 87.3% | 90.1% | 62.5% | 10.7% | 26 µs |
| MSFT | 99.93% | 99.83% | 87.3% | 88.1% | 91.3% | 70.8% | 19.4% | 23 µs |

- Per-day accuracy ranges from 85.3% to 91.0%. No matched trade is unsigned: every trade had a prevailing quote and
  an earlier differing price.
- **WRDS cross-check: not available.** taqmsec.wct_YYYYMMDD has no trade-direction column. Its `type` column is 'T'
  on every row looked at; the other columns are the prevailing NBBO (nbb, nbo, qtime). It was not downloaded.

## 4. Horizons, 5 to 120 s (descriptive; horizons.csv)

S3 is the combined signal; S4 is at lot 100 and lot 1. C − A is shown with its paired day-bootstrap interval.

| stock | h (s) | S3 A | S3 C | S3 C − A [95%] | S4 lot 100 C − A [95%] | S4 lot 1 C − A [95%] |
|---|---|---|---|---|---|---|
| INTC | 5 | −0.028 | +0.045 | +0.073 [+0.049, +0.098] | +0.051 [−0.045, +0.161] | −0.034 [−0.065, −0.001] |
| INTC | 10 | −0.031 | +0.007 | +0.038 [+0.004, +0.068] | +0.029 [−0.033, +0.093] | −0.004 [−0.045, +0.046] |
| INTC | 30 | −0.112 | −0.129 | −0.017 [−0.084, +0.046] | +0.022 [−0.010, +0.051] | +0.006 [−0.022, +0.036] |
| INTC | 60 | +0.321 | +0.399 | +0.078 [−0.002, +0.159] | +0.007 [−0.029, +0.051] | +0.000 [−0.043, +0.055] |
| INTC | 120 | −0.044 | −0.095 | −0.051 [−0.268, +0.162] | +0.025 [−0.031, +0.095] | +0.023 [−0.034, +0.093] |
| CSCO | 5 | −0.039 | +0.033 | +0.072 [+0.053, +0.093] | −0.033 [−0.201, +0.177] | −0.041 [−0.064, −0.019] |
| CSCO | 10 | −0.009 | +0.077 | +0.087 [+0.044, +0.126] | −0.022 [−0.121, +0.098] | −0.042 [−0.078, −0.010] |
| CSCO | 30 | −0.048 | −0.018 | +0.030 [−0.064, +0.134] | −0.017 [−0.037, +0.007] | −0.028 [−0.066, +0.007] |
| CSCO | 60 | +0.033 | +0.056 | +0.023 [−0.087, +0.119] | −0.021 [−0.063, +0.009] | −0.020 [−0.071, +0.015] |
| CSCO | 120 | −0.130 | −0.149 | −0.020 [−0.142, +0.138] | −0.031 [−0.076, +0.007] | −0.029 [−0.072, +0.007] |
| MSFT | 5 | +0.045 | +0.051 | +0.006 [−0.007, +0.019] | +0.024 [−0.047, +0.098] | +0.009 [−0.032, +0.047] |
| MSFT | 10 | +0.079 | +0.088 | +0.009 [−0.009, +0.030] | +0.022 [−0.012, +0.063] | +0.008 [−0.032, +0.050] |
| MSFT | 30 | +0.102 | +0.067 | −0.035 [−0.076, +0.008] | +0.022 [−0.012, +0.055] | +0.017 [−0.033, +0.063] |
| MSFT | 60 | +0.230 | +0.219 | −0.012 [−0.087, +0.057] | −0.005 [−0.050, +0.038] | −0.005 [−0.059, +0.046] |
| MSFT | 120 | −0.194 | −0.217 | −0.023 [−0.154, +0.090] | +0.018 [−0.031, +0.062] | +0.017 [−0.035, +0.067] |

- In INTC and CSCO, at 5 and 10 s, the consolidated flow gives a **systematically higher S3 slope** than ITCH, by
  about +0.04 to +0.09, with intervals excluding zero. At 5 s this flips the sign of the slope from slightly
  negative to slightly positive.
- B, the Nasdaq trades signed by Lee-Ready (horizons.csv, columns `_B`), stays close to A at those horizons. So
  this comes from the trade universe, not from signing.
- At short horizons a cross-section on TAQ would see a different flow signal than one on ITCH.
- At lot 100 and short horizons S4 mostly measures rounding (see the horizon sweep report). Lot 1 is the reading
  there.

## 5. Filters (filters.csv)

- **Trades.** No suffixed rows. tr_corr ≠ '00' removed 0 to 14 rows per stock-day. Outside 09:30 to 16:00 removed
  217 to 38,956 rows, mostly pre- and post-market. About 24% of consolidated segment volume is on Nasdaq.
  Sale-condition counts inside the segment are listed per stock-day; there is no sale-condition filter (section 7).
- **NBBO.** No suffixed rows; 0 to 7 non-positive records per stock-day. Locked records: 5,183 to 115,583 per
  stock-day (about 7% of records), but only 0.04% to 0.30% of segment time. Crossed: up to 634 records, a negligible
  share of time.

## 6. Scale (scale.csv)

Per stock-day, mean over the 24:

| item | mean per stock-day |
|---|---|
| rows | 596k NBBO, 132k trades |
| parquet size | 9.0 MB |
| download (one WRDS connection, serial) | 16 s; range 5 to 60 s, the longest on 2019-01-30 (first queries) and on the heaviest MSFT day |
| processing of variant C (read, filter, sign, grid, statistics at 30 s) | 1.1 s |

Extrapolated linearly to 500 stocks × 250 days (125,000 stock-days):

| item | mean stock-day | median stock-day |
|---|---|---|
| data | 1.13 TB | 1.01 TB |
| download time | 1.96 M s, about 545 h or 23 days serial | 1.44 M s |
| processing time | 139,000 s, about 39 h single core | — |

This is an **upper-side estimate**. INTC, CSCO and MSFT are among the most active stocks. A typical S&P 500 stock
has fewer quotes and trades, and the download time looks mostly proportional to rows, plus a few seconds of fixed
cost per query. Several parallel WRDS sessions would divide the wall time; WRDS limits on concurrent queries were not
tested.

## 7. Doubts and deviations

- **Working directory.** `~/mfg` did not exist. It was created as a git worktree of the existing repository, on new
  branch taq-check from origin/reversal-check. The original working tree (branch paper-figures) was not touched.
- **pyarrow.** The project environment (.venv-abides) had no parquet reader. pyarrow 16.1.0 was installed into it
  with `--no-deps`; numpy 1.26.4 and pandas 1.5.3 are unchanged. wrds was not installed there.
- **Duo and password.** No Duo or password prompt appeared; the connection used ~/.pgpass.
- **Added descriptive variants.** D (NBBO mid + TAQ Nasdaq trades) and C_qA (C with A's Q) are not part of the
  criterion. They were added because C − B mixes two changes.
- **Matching uses the SIP timestamp** (time_m). The median offset to ITCH is about 25 µs, so the 1 ms tolerance
  does not bind. part_time was downloaded but not used.
- **Tick test.** It runs on the consolidated tape, including TRF prints (ex = 'D', about a fifth of trades), which
  can be reported late. B and D use the same signs as C, restricted to Nasdaq trades.
- **No sale-condition filter** was specified. C therefore includes average-price ('W'), derivatively priced ('4')
  and other conditioned prints in the segment. A sale-condition filter might narrow C − D. Testing that would be a
  change to the fixed plan and was not done.
- **Locked and crossed NBBO** records were dropped and the previous valid quote was carried forward, both for the
  grid and for Lee-Ready. Their share of time is small (section 5).
- **C's parent size** is its own, about four times A's. Impact-free, it matters only through lot rounding, but that
  rounding is part of C − A (see C_qA).
- **Random generators.** Paired intervals at 30 s use default_rng(20261129). The horizon paired intervals use
  default_rng(20261130); the plan named no seed for them.
- **Unchanged files.** No existing report, addendum, plan, results or checksum file was modified. .gitignore gained
  `data/taq/`.

## 8. Exploratory follow-up (after results)

**Added after the results above were known. Descriptive only: none of this is the pre-registered test, and it
changes neither the plan, the verdict in section 1, nor any committed result.**

- Code: simrel/experiments/taq_followup.py (project environment) and simrel/experiments/taq_serverside.py (WRDS
  venv).
- New files: results/simrel/goal2/taq_check/followup_horizons.csv, followup_dropped.csv, followup_scale_local.csv,
  followup_scale_server.csv.
- Bootstrap: 2,000 paired day resamples per stock and horizon, default_rng(20261201). The variants and differences
  of a stock and horizon share one set of draws.
- Because the seed differs from section 1, the C − A intervals here differ slightly from it. For example, CSCO's S3
  is [−0.065, +0.138] here against [−0.059, +0.134] there. Section 1 stands.
- The point estimates at 30 s equal summary.csv (checked in the code).

### 8.1 D − A at 30 s (NBBO mid + TAQ Nasdaq trades signed by Lee-Ready, against ITCH)

| stock | S3 slope D − A [95%] | within ±0.10 | S4 D − A, lot 100 [95%] | within ±0.05 |
|---|---|---|---|---|
| INTC | −0.011 [−0.035, +0.017] | yes | +0.012 [−0.016, +0.042] | yes |
| CSCO | +0.011 [−0.031, +0.048] | yes | −0.011 [−0.037, +0.014] | yes |
| MSFT | −0.033 [−0.062, −0.007] | yes | +0.014 [−0.020, **+0.052**] | no |

- Restricted to Nasdaq's own trades, TAQ comes close to the bounds: INTC and CSCO pass both. MSFT misses S4 by
  0.002 bp at lot 100; at lot 1 it is [−0.020, +0.046].
- MSFT's S3 difference excludes zero, though it is small and within the bound. MSFT is the stock in which the NBBO
  mid most often differs from Nasdaq's book mid (section 2).
- Same caution as section 1: with eight days, these intervals are rough.

### 8.2 C-filtered: consolidated trades without TRF and without non-regular sale conditions

**Definition.**

- Trades are signed as in C: Lee-Ready on the full consolidated tape, so the tick test still sees the dropped
  prints. The mid is the NBBO mid as in C.
- Dropped: (a) every trade with ex = 'D' (FINRA TRF/ADF, off-exchange); (b) every trade whose sale condition
  contains a character other than '@' (regular), ' ' (blank), 'F' (intermarket sweep) or 'I' (odd lot).
- **Parent size fixed at A's Q in shares** (INTC 12,600, CSCO 9,100, MSFT 18,000), so lot rounding is the same as
  in A.

**Volume dropped** (followup_dropped.csv), 09:45 to 15:45, all 24 stock-days, share of segment volume:

| dropped | trades | share of volume |
|---|---|---|
| exchange D (TRF/ADF) | 592,334 | 34.1% |
| sale conditions, by code (whether or not on TRF) | | |
| `@4 W` (derivatively priced, average price) | 7,969 | 0.69% |
| `@7 V` (qualified contingent, contingent) | 938 | 0.51% |
| `@7 W` (qualified contingent, average price) | 33 | 0.39% |
| `@7` (qualified contingent) | 10 | 0.15% |
| `@  V` (contingent) | 1 | 0.10% |
| `@4` (derivatively priced) | 2 | 0.09% |
| `@4 I` (derivatively priced, odd lot) | 9,476 | 0.07% |
| `N4 W` (next day, derivatively priced, average price) | 1 | 0.01% |

The other codes dropped are each below 0.005% of volume: `@  W`, `@F W`, `@  P`, `@4 P`, `@ ZI`, `@7 I`, `C`,
`C  I`, `C  W`, `C ZI`, `N`, `N  I`, `N  W`, `R`, `R  I`, `R  W`, `R4 W`. They are W average price, P prior
reference, Z out of sequence, C cash, N next day, R seller.

- Sale-condition drops total about 2.1% of volume. All but 0.64 percentage points are TRF prints anyway; the
  exceptions are the exchange-reported `@7 W`, `@7` and `@  V`.
- C-filtered keeps 65.3% of consolidated segment volume: INTC 70%, CSCO 66%, MSFT 62%.

**C-filtered − A at 30 s**, against the same bounds (descriptive):

| stock | S3 slope [95%] | within ±0.10 | S4 lot 100 [95%] | within ±0.05 |
|---|---|---|---|---|
| INTC | −0.014 [−0.073, +0.046] | yes | +0.009 [−0.025, +0.044] | yes |
| CSCO | +0.041 [−0.025, +0.0995] | yes (just) | −0.029 [**−0.082**, +0.019] | no |
| MSFT | −0.016 [−0.048, +0.012] | yes | +0.006 [−0.039, +0.047] | yes |

- Filtering removes MSFT's S4 failure and brings CSCO's S3 just inside the bound.
- CSCO's S4 now fails on the other side: the lower end is −0.082 at lot 100 and −0.072 at lot 1.
- So filtering does not make all three stocks pass both bounds. The failures move rather than disappear, consistent
  with the bounds being tight relative to what eight days can resolve.
- C-filtered − C (both at A's Q) is small everywhere: |S3| ≤ 0.019 and |S4| ≤ 0.008.

**C-filtered − A at all horizons** (S4 at lot 100 and lot 1; * = interval excludes zero):

| stock | h (s) | S3 slope [95%] | S4 lot 100 [95%] | S4 lot 1 [95%] |
|---|---|---|---|---|
| INTC | 5 | +0.082 [+0.066, +0.101]* | −0.068 [−0.123, −0.000]* | −0.041 [−0.073, −0.006]* |
| INTC | 10 | +0.042 [+0.015, +0.069]* | −0.031 [−0.086, +0.023] | −0.019 [−0.055, +0.016] |
| INTC | 30 | −0.014 [−0.073, +0.046] | +0.009 [−0.025, +0.044] | +0.011 [−0.022, +0.043] |
| INTC | 60 | +0.025 [−0.038, +0.087] | +0.008 [−0.032, +0.056] | +0.014 [−0.027, +0.063] |
| INTC | 120 | −0.091 [−0.236, +0.055] | +0.039 [−0.016, +0.101] | +0.038 [−0.017, +0.099] |
| CSCO | 5 | +0.113 [+0.098, +0.127]* | −0.113 [−0.200, −0.018]* | −0.045 [−0.073, −0.013]* |
| CSCO | 10 | +0.103 [+0.065, +0.142]* | −0.064 [−0.107, −0.024]* | −0.034 [−0.071, +0.006] |
| CSCO | 30 | +0.041 [−0.025, +0.100] | −0.029 [−0.082, +0.019] | −0.025 [−0.072, +0.019] |
| CSCO | 60 | +0.020 [−0.047, +0.083] | −0.028 [−0.081, +0.020] | −0.022 [−0.074, +0.022] |
| CSCO | 120 | −0.031 [−0.144, +0.074] | −0.033 [−0.089, +0.018] | −0.032 [−0.087, +0.018] |
| MSFT | 5 | +0.004 [−0.000, +0.008] | +0.001 [−0.063, +0.053] | +0.001 [−0.035, +0.030] |
| MSFT | 10 | +0.005 [−0.010, +0.021] | −0.002 [−0.034, +0.040] | −0.001 [−0.036, +0.036] |
| MSFT | 30 | −0.016 [−0.048, +0.012] | +0.006 [−0.039, +0.047] | +0.004 [−0.040, +0.042] |
| MSFT | 60 | −0.016 [−0.079, +0.036] | −0.010 [−0.057, +0.030] | −0.010 [−0.057, +0.030] |
| MSFT | 120 | +0.030 [−0.092, +0.148] | +0.001 [−0.038, +0.039] | +0.001 [−0.038, +0.039] |

### 8.3 Short horizons, 5 and 10 s, by variant

C uses its own Q (as in section 4); C-filtered and D use A's Q. * = interval excludes zero.

| stock | h (s) | variant | S3 slope [95%] | S4 lot 100 [95%] | S4 lot 1 [95%] |
|---|---|---|---|---|---|
| INTC | 5 | A | −0.028 [−0.087, +0.024] | −0.102 [−0.230, +0.007] | +0.004 [−0.051, +0.076] |
| INTC | 5 | C | +0.045 [−0.019, +0.089] | −0.051 [−0.091, −0.016]* | −0.029 [−0.068, +0.030] |
| INTC | 5 | C-filtered | +0.053 [−0.005, +0.100] | −0.170 [−0.335, −0.017]* | −0.037 [−0.089, +0.039] |
| INTC | 5 | D | −0.027 [−0.090, +0.032] | −0.095 [−0.249, +0.035] | +0.003 [−0.040, +0.060] |
| INTC | 10 | A | −0.031 [−0.104, +0.040] | −0.058 [−0.133, +0.010] | −0.013 [−0.087, +0.077] |
| INTC | 10 | C | +0.007 [−0.096, +0.099] | −0.029 [−0.072, +0.021] | −0.017 [−0.063, +0.047] |
| INTC | 10 | C-filtered | +0.011 [−0.085, +0.095] | −0.089 [−0.174, −0.005]* | −0.032 [−0.085, +0.038] |
| INTC | 10 | D | −0.026 [−0.109, +0.057] | −0.061 [−0.149, +0.021] | −0.010 [−0.062, +0.058] |
| CSCO | 5 | A | −0.039 [−0.102, +0.019] | −0.014 [−0.308, +0.243] | +0.018 [−0.023, +0.058] |
| CSCO | 5 | C | +0.033 [−0.033, +0.095] | −0.047 [−0.146, +0.049] | −0.023 [−0.054, +0.012] |
| CSCO | 5 | C-filtered | +0.074 [+0.011, +0.130]* | −0.127 [−0.479, +0.193] | −0.027 [−0.066, +0.013] |
| CSCO | 5 | D | −0.042 [−0.101, +0.012] | −0.027 [−0.351, +0.252] | +0.003 [−0.037, +0.043] |
| CSCO | 10 | A | −0.009 [−0.081, +0.063] | +0.003 [−0.188, +0.166] | +0.030 [−0.020, +0.080] |
| CSCO | 10 | C | +0.077 [−0.023, +0.174] | −0.019 [−0.095, +0.053] | −0.012 [−0.055, +0.035] |
| CSCO | 10 | C-filtered | +0.094 [−0.005, +0.186] | −0.061 [−0.282, +0.128] | −0.004 [−0.059, +0.052] |
| CSCO | 10 | D | −0.005 [−0.080, +0.071] | −0.019 [−0.236, +0.169] | +0.019 [−0.036, +0.067] |
| MSFT | 5 | A | +0.045 [−0.009, +0.107] | −0.028 [−0.139, +0.073] | −0.010 [−0.073, +0.050] |
| MSFT | 5 | C | +0.051 [−0.013, +0.124] | −0.005 [−0.046, +0.045] | −0.001 [−0.040, +0.035] |
| MSFT | 5 | C-filtered | +0.049 [−0.008, +0.111] | −0.027 [−0.193, +0.114] | −0.009 [−0.058, +0.031] |
| MSFT | 5 | D | +0.041 [−0.016, +0.102] | −0.008 [−0.173, +0.131] | +0.005 [−0.049, +0.047] |
| MSFT | 10 | A | +0.079 [−0.005, +0.173] | −0.025 [−0.092, +0.040] | −0.012 [−0.079, +0.044] |
| MSFT | 10 | C | +0.088 [−0.012, +0.200] | −0.003 [−0.055, +0.050] | −0.004 [−0.053, +0.043] |
| MSFT | 10 | C-filtered | +0.084 [−0.010, +0.191] | −0.027 [−0.117, +0.062] | −0.013 [−0.077, +0.039] |
| MSFT | 10 | D | +0.071 [−0.021, +0.170] | −0.021 [−0.106, +0.062] | −0.005 [−0.068, +0.047] |

**Does the positive 5 to 10 s S3 under C survive the filters? Yes, and in INTC and CSCO it grows.**

- The C − A shift (section 4) was about +0.07 to +0.09. C-filtered − A is +0.082 (INTC, 5 s), +0.113 (CSCO, 5 s)
  and +0.103 (CSCO, 10 s), with intervals excluding zero.
- D, Nasdaq trades only, shows no such shift (D ≈ A).
- So the extra short-horizon continuation comes from the **lit, non-Nasdaq exchanges' regular-way trades**, not
  from TRF prints or odd sale conditions. Off-exchange prints, if anything, dilute it.
- MSFT shows no shift in any variant.
- At the variant level, only CSCO C-filtered at 5 s has an S3 interval that excludes zero: +0.074 [+0.011, +0.130].
- A plausible reading, not tested here: Nasdaq-only flow misses the part of order-flow imbalance executed on other
  lit venues, and that part predicts the next 5 to 10 s mid move.

**Does S4 differ from zero at any horizon in any variant?**

- Over all variants (A, B, C, C at A's Q, D, C-filtered), the five horizons, both lots and the three stocks, the S4
  interval excludes zero in 3 of 180 cases. All three are INTC at lot 100: C at 5 s (−0.051), and C-filtered at
  5 s (−0.170) and 10 s (−0.089).
- At lot 1, which the horizon sweep uses for reading short horizons because lot 100 there mostly measures rounding,
  **no variant at any horizon excludes zero.**
- 3 of 180 is below the 9 expected by chance at 95%.
- So no variant shows an impact-free gain or loss. The shift in S3 at 5 to 10 s does not become a timing gain for
  P6.

### 8.4 Scale: binned aggregates only, and server-side computation

**Aggregates only.** The reversal statistics need, per stock-day, only:

- the 5 s and 30 s bins of volume and signed volume (30 s bins are sums of six 5 s bins from 09:45);
- the NBBO mid on the 5 s grid.

That is 4,320 × 2 + 4,321 values, about 70 kB, against about 9 MB of raw ticks.

- **Local, from the downloaded parquet** (followup_scale_local.csv, one core): 0.43 s per stock-day (0.18 to
  1.10 s). Of this, 0.41 s is reading and filtering and 0.02 s is signing and binning. For 125,000 stock-days that is
  about 15 core-hours, but only after the raw download (16 s per stock-day, section 6).
- **Server-side, in WRDS's PostgreSQL** (simrel/experiments/taq_serverside.py, followup_scale_server.csv): one SQL
  query per stock-day computes the 5 s bins of volume and Lee-Ready signed volume, and the 5 s NBBO mid grid,
  entirely on the server. The pg_indexes catalogue lists no indexes on these tables, so the query uses no index
  lookups. It merges trades, valid NBBO records and grid times into one time-ordered stream and carries the
  prevailing quote and the tick test forward with window functions.
  - **The result is identical to the local computation in all 24 stock-days.** Every 5 s bin of volume and signed
    volume, and every grid mid, is equal.
  - Wall time: 2.6 s per stock-day on average (2.1 to 4.2 s), returning about 8,600 rows.
  - For 500 × 250 stock-days: about 325,000 s, or 90 hours, on one serial connection, against about 545 hours to
    download raw ticks. Output is about 125,000 × 70 kB ≈ 9 GB instead of about 1.1 TB.
  - It runs over the ordinary WRDS PostgreSQL connection used for the download; it needs no WRDS Cloud batch job.
  - The C-filtered filters (ex <> 'D', sale-condition test) and the Nasdaq-only restriction are one WHERE clause
    each. Several queries in parallel would cut the wall time further; WRDS's limits on concurrent queries were not
    tested.
- **WRDS Cloud** (SSH and the grid, with Python or SAS reading TAQ directly) was not tried: it needs an interactive
  SSH login with Duo. It would remove the transfer step as well, but the SQL route already moves only the
  aggregates.
- **Caveat:** these are the three most active stocks of the sample. A typical S&P 500 stock has fewer rows, so the
  per-stock-day times are, if anything, high. The derived aggregates come from licensed data and are kept in
  data/taq/ (git-ignored).
