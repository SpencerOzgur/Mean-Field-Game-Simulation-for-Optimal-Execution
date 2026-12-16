# TAQ cross-section by tick-size regime: plan for an exploratory robustness check

Written 16 December 2026 on branch `taq-xsec`, before any statistic in this plan was computed.

**EXPLORATORY.** This check was designed after the single pre-registered run (`simrel/reports/taq_xsec_plan.md`,
markers `data/taq_xsec/ANALYSIS_STARTED` / `ANALYSIS_DONE`). The thresholds were proposed by a co-author. Nothing here
changes or replaces a pre-registered result, and every table and figure carries the label "exploratory".

## 0. What has already been seen (disclosure)

- **The check is not blind.** `simrel/reports/taq_xsec_exploratory.md` (10 December 2026) already reports S4 at 30 s
  in bp:
  - by relative-tick group, with other cuts (< 1, 1–3, 3–10, ≥ 10 bp);
  - as a ratio to the mean half-spread;
  - as shares of stocks reaching each family value.
- **Group sizes below were computed while writing this plan.** They come from `tick_bp` and `spread_ticks` per
  stock-day in `data/taq_xsec/analysis_stockdays.parquet`, and from the `retained` flag in
  `results/simrel/goal2/taq_xsec/stocks.csv`. Only those columns were read. No S3 or S4 value was read, computed or
  displayed for this plan.

## 1. Stocks and variants

- **Stocks.** Retained stocks only (at least 100 valid days, as in the run): 439 in the all-exchange C-filtered
  variant, 418 in the Nasdaq-only D variant.
- **Valid days.** The valid days of each stock and variant are exactly the stock-day rows in
  `analysis_stockdays.parquet`. Checked: for every retained stock and variant, the row count equals `n_valid_days` in
  `stocks.csv`, and non-retained stocks have no rows.
- **Variants.** Both are reported throughout:
  - **C:** all exchanges, C-filtered trades.
  - **D:** Nasdaq trades only.
- **Tick and spread are the same in both variants.** `tick_bp` and `spread_ticks` are NBBO quantities: on every
  stock-day present in both variants they are identical. Group membership is computed per variant over that variant's
  valid days. For the 418 stocks present in both variants, every stock falls in the same group in both variants, under
  both splits. The 21 stocks only in C are all in the large-tick group of Split A.

## 2. Split A: relative tick (reported first)

- **Measure.** Relative tick = 1 cent / price, in bp. For each stock, take the median over its valid 2019 days of the
  stored daily `tick_bp`. That is 1 cent over the day's mean mid in the 30 s segment, × 10⁴
  (`taq_xsec_analysis.py` line 200).
- **Groups.**
  - large: ≥ 1.5 bp (price ≤ about $66.7)
  - medium: 0.4 to < 1.5 bp
  - small: < 0.4 bp (price > $250)

| Variant | large | medium | small | total |
|---|---|---|---|---|
| C-filtered | 330 | 94 | **15** | 439 |
| D | 309 | 94 | **15** | 418 |

**The small group has fewer than 40 stocks, so tercile groups are also defined.**
- Terciles of the per-stock median relative tick, per variant:
  - C: cuts at 1.853 and 4.918 bp.
  - D: cuts at 1.750 and 4.774 bp.
  - That gives 146–147 stocks per tercile in C and 139–140 in D. Stocks at a cut go to the lower tercile.
- **Reporting order.** The fixed-threshold groups are reported first, because their cut-offs have an economic meaning
  that terciles lack. All three terciles lie above 0.4 bp, except that the bottom tercile contains the 15 small-tick
  stocks. So terciles do not isolate the small-tick regime.
- The small group (n = 15) is reported with its interval and flagged "n < 40; not interpreted on its own".
- The criterion in section 5 is evaluated on both the fixed groups and the terciles.

## 3. Split B: quoted spread in ticks

- **Measure.** For each stock, the median over valid days of the stored daily `spread_ticks`.
  - That stored value is the day's **mean** quoted NBBO spread over the 5-second grid, divided by the tick
    (`taq_xsec_analysis.py` line 201).
  - A within-day median spread is not stored, so this is "median over days of the daily mean spread".
  - Building a within-day median would require reading the per-stock-day files in `data/taq_xsec/days/`. That is not
    planned.
- **Groups.**
  - large-tick: ≤ 1.5 ticks
  - medium: > 1.5 to ≤ 3 ticks
  - small-tick: > 3 ticks

| Variant | large-tick | medium | small-tick | total |
|---|---|---|---|---|
| C-filtered | 70 | 88 | 281 | 439 |
| D | 70 | 88 | 260 | 418 |

- Every group has at least 40 stocks, so terciles are not needed. (For reference, the tercile cuts would be C 2.81 and
  9.25 ticks, D 2.67 and 7.97 ticks.)
- **The two splits overlap only partly.** Split A × Split B, variant C:

  | Split A group | large-tick (B) | medium (B) | small-tick (B) |
  |---|---|---|---|
  | large | 69 | 76 | 185 |
  | medium | 1 | 12 | 81 |
  | small | 0 | 0 | 15 |

  Many low-priced stocks are wide-spread small caps.

## 4. Statistics, per group, per variant

All statistics are at the 30 s horizon and at lot 1, the run's backtest. Each is given for the whole day
(09:45–15:45) and for 09:45–10:15.

**(a) Median S3 and S4 across the group's stocks, in bp and in ticks, with 95% stock-bootstrap intervals.**
- Method: resample the group's stocks with replacement, 2,000 draws, percentile interval.
  `np.random.default_rng(20261216)`, with a separate stream per group (`default_rng([20261216, split, variant, group])`).
- Whole-day inputs are read from `results/simrel/goal2/taq_xsec/stocks.csv`: `S3_30_bp`, `S3_30_t`, `S4_30_bp`,
  `S4_30_t`.
- 09:45–10:15 inputs:
  - **S4 in bp** is read from `results/simrel/goal2/taq_xsec_exploratory/tod_stocks.csv`: `S4_open_bp` and its
    stock-level interval.
  - **S3 (bp and ticks) and S4 in ticks are not stored** for the opening window. See section 6.

**(b) Median S4 as a percentage of the half-spread.**
- For each stock: S4_30_bp / mean half-spread × 100. The mean half-spread is the mean over valid days of
  `spread_ticks` × `tick_bp` / 2. Both values are read from `taq_xsec_exploratory/stocks_bp.csv`
  (`S4_30_over_half_spread`, `half_spread_bp_mean`).
- Then take the group median, with a stock-bootstrap interval as in (a).
- For 09:45–10:15, the whole-day half-spread is used, because an opening-window half-spread is not stored (section 6).

**(c) Share of stocks reaching each family value, with Wilson 95% intervals.** A stock counts when its stock-level 95%
interval for S4 in bp lies at or below the family value: `S4_30_bp_hi` ≤ value (`S4_open_bp_hi` for 09:45–10:15).
- The family values are lot-1, 30 s values from the run's `horizons.csv`:
  - agent-mix −1.885 bp
  - latent −1.377 bp
  - queue-reactive −0.326 bp
- The stock-level intervals are the run's own, with day draws from `default_rng([20261129, permno])` and 2,000
  resamples. They are not recomputed.

**(d) Share of stocks whose timing gain exceeds 10% and 50% of their half-spread, with Wilson intervals.**
- Timing gain = −S4_30_bp: positive when TWAP-versus-P6 timing gains, the same sign convention as the families.
- Point estimates per stock, compared with 0.10 × and 0.50 × that stock's mean half-spread.

**Rounding.** bp to 3 decimals, ticks to 4, percentages to 1, shares as k / n and %.

## 5. Pre-stated criterion: "economically negligible"

A group **passes** when both conditions hold:
1. the median over its stocks of (timing gain / half-spread) is **below 10%**, as a point estimate; and
2. the share of its stocks reaching the agent-mix level in bp (section 4c, agent-mix −1.885) is **below 5%**, as a
   point estimate.

**Reporting.**
- Pass or fail is reported for every group, both variants, both splits (fixed groups and terciles for Split A).
- The **whole day is primary**. The 09:45–10:15 window is reported as a secondary pass or fail.
- The Wilson upper bound for condition 2, and the bootstrap upper bound for condition 1, are shown next to each
  verdict. They do not change it.
- "Negligible in every group" requires every group to pass. A group with n < 40 is still evaluated, but flagged.

## 6. Inputs that are not stored (needs your decision before step 2)

**Opening window (09:45–10:15).**
- Stored: only S4 in bp, with its stock-level interval (`tod_stocks.csv`).
- Not stored: S3 in bp, S3 in ticks, S4 in ticks (with intervals), and an opening-window half-spread.
- They can be computed by the method `taq_xsec_exploratory.py` used for `tod_stocks.csv`: windows 0–2 of the 600 s
  grid, from the per-stock-day files already pulled (`data/taq_xsec/days/*.parquet`), with the run's day draws.
- That is a recomputation from local data that has already been pulled. It does **not** use raw TAQ, and it needs **no
  WRDS query**.
- **Your options:**
  - **(i)** approve that recomputation; or
  - **(ii)** report the opening window for S4 in bp only, with whole-day half-spreads, and leave the other opening
    cells empty.
- Whole-day statistics need nothing new.

## 7. Outputs (step 2, after "go")

**Script.** `simrel/exploratory/taq_xsec_ticksplit.py` (new). It reads only the files named above and asserts:
- that its whole-day S4 in bp matches `stocks.csv` for every stock;
- that its group sizes match section 2 and section 3.

**Tables** in `results/simrel/goal2/taq_xsec_ticksplit/`:
- `groups.csv`: per stock: variant, permno, ticker, median tick, median spread in ticks, Split A group, tercile,
  Split B group.
- `split_A.csv`, `split_A_terciles.csv`, `split_B.csv`: the statistics of section 4.
- `criterion.csv`.
- `fig_xsec_ticksplit_values.csv`.

**Report.** `simrel/reports/taq_xsec_ticksplit.md`, with one LaTeX-ready table per split and the criterion verdicts.

**Figure.** `fig_xsec_ticksplit.pdf`:
- Box plots of per-stock whole-day S4 at 30 s in bp, by group.
- Panels: Split A, Split B; C-filtered and D.
- The three family values drawn as horizontal lines, in the colours of the shared style module (`paper_style.py`).
- Group n under each box.

**Nothing is committed.** No existing plan, addendum, note, report or checksum file is edited. No TAQ data is written
outside `data/`.
