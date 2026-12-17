# Small-tick robustness pilot: report

Written 17 December 2026 on branch `small-tick-pilot`, after Runs A and B finished. For paper Section 8.

**Governing documents:**
- Plan `simrel/reports/small_tick_pilot_plan.md` (commit 299514a).
- Addendum 1 (512c9b0) and addendum 2 (b5365df).
- Run record `simrel/reports/small_tick_pilot_run_record.md` (adbf469).

**Code and outputs:**
- Analysis: `simrel/exploratory/small_tick_pilot_analyse.py`.
- Tables (CSV): `results/simrel/small_tick_pilot/analysis/`.
- Figure: `results/simrel/small_tick_pilot/fig_small_tick.pdf`.
- Per-seed data: `results/simrel/small_tick_pilot/raw/` (git-ignored, kept).

**What was run:** 12 markets: 6 agent-mix (XST_a06, a08, a09, a10, a12, a13) and 6 latent (XST_l01–l06).
- Regimes: the 10 bp reference, T-large (4.33 bp tick), T-medium (0.99 bp) and T-small (0.30 bp), plus T-small with no
  gaps.
- Sizes 5% and 15% of ten-minute volume, seeds 0–99.
- 408 cells and 571,200 strategy runs, with 0 failed runs and no missing costs.
- The rules use point estimates. The 95% intervals are the plan's market bootstrap (`default_rng(20261219)`, 2,000
  resamples) unless marked otherwise.

## 1. Verdict

### R1, "TWAP's standing depends on tick": **met in T-small, by criterion (b). Not met in T-large or T-medium.**

**Criterion (b), always-TWAP regret (cross-fitted).**
- The regret rises from 0.81 bp at 10 bp to 1.98 bp at T-small, a rise of **1.17 bp** against the 1.0 bp threshold.
  - The plan's interval is [0.03, 2.61]. The market-only interval is in the R1 table below.
  - The regret rises in all 12 markets, and by at least 1 bp in 7 of them.
- In T-medium the rise is 0.93 bp, just under the threshold. In T-large it is 0.00 bp.

**Criterion (a), cost of keeping the 10 bp best strategy (cross-fitted).** It reaches 0.5 bp in only 0, 3 and 3 of 24
cells in T-large, T-medium and T-small, against the 12 the rule needs.

**What the rule detected.** The best strategy did not change. TWAP fell further behind it.
- P6_signal_reversal is the best strategy in 9 or 10 of the 12 markets in every regime.
- Both costs fall as the tick shrinks. From 10 bp to T-small, averaged over markets and sizes:
  - TWAP's cost falls by 3.54 bp;
  - the best strategy's cost falls by 4.47 bp.
- So the rise comes from the best strategy gaining more from the finer grid and narrower spread than TWAP does.
- The rise is concentrated in agent mix: 1.74 bp there, against 0.60 bp in latent.

**How firm the threshold crossing is:**
- The rise clears the 1.0 bp threshold by 0.17 bp.
- The plan's interval only just excludes 0.
- T-small is a grid-fineness stress test, not a calibrated stock (addendum 1, section 2).
- The gain comes from a signal-driven strategy profiting from continuation. In these markets, continuation (S4) is
  8–50 times stronger than in real stocks, and it grows as the tick shrinks (table (iii)).
- By the plan's conclusion rule, this is reported as a regime-dependent limitation: at a 0.30 bp tick, in these markets,
  always-TWAP gives up about 2 bp to the best strategy, against about 0.8 bp at 10 bp.

**What randomised TWAP recovers.** The plan requires this whenever a rule is met.
- With the predator off it costs about the same as TWAP (table (i), last column). It does not recover the regret, which
  is a gap to a signal-driven schedule rather than a cost of predictability.
- Against predators it does recover something: see R2 and table (ii).

### R2, "predation pays at small tick": **not met in any regime.**

| | Requirement | Result |
|---|---|---|
| (a) Pooled P&L against TWAP | at least 0 bp | Below 0 in every regime, for both rational arms, with every interval below 0 |
| (b) TWAP's cost rises by ≥ 1 bp | in 8 of 12 markets | In at most 2 markets, in any regime and arm |

Both rational arms lose money against TWAP at 15%. The loss shrinks as the spread narrows:

| Arm | 10 bp | T-large | T-medium | T-small |
|---|---|---|---|---|
| rational_medium | −0.75 | −0.53 | −0.29 | −0.23 |
| rational_strong | −2.15 | −1.74 | −1.45 | −1.17 |

Values are bp of order value. The median spread falls from 10.5 bp to 2.2 bp over the same regimes.
- With the 0.3 bp fee, every loss is larger by 0.1–0.3 bp.
- The predator detects TWAP in 68% of 15% runs, and randomised TWAP in 3–4%.

**Conclusion.**
- Predation against TWAP does not pay at any tick in this pilot. That robustness result holds across tick regimes.
- TWAP's "hard to beat" standing holds at 4.33 bp and 0.99 bp. At 0.30 bp it weakens just past the pre-registered
  threshold (R1(b)). The best strategy stays the same; only the margin by which it beats TWAP grows.

## 2. Agent-mix T-small markets: the closest the pilot gets to the liquid regime (descriptive)

**Why these markets come first.** The six agent-mix markets at T-small have a spread of 0.6–3.6 bp and a top of book of
0.004–0.011 of ten-minute volume. Both are at or below liquid stocks' (about 1.9 bp and 0.0121, INTC/CSCO median). So
they are the nearest the pilot gets to the regime where predation on order schedules is documented. One latent market
(XST_l04, 0.0104) is also at or below 0.0121, and is shown below them.

**Selection caveat.** 7 of the 13 agent-mix draws examined were dropped because their variance could not be matched:
their 600 s moves are heavy-tailed, so the check intervals were too wide (run record). The kept agent-mix markets are
therefore the calmer ones. Predation might fare differently in markets with larger, more sudden price moves.

**Results:**
- **Detection.** The detector finds TWAP in essentially every run (trigger rate 0.99–1.00).
- **Rational predators lose in every market.** Every point estimate is negative. One per-market interval reaches 0
  (XST_a08, rational_medium, −0.07 [−0.15, 0.00]).
- **Smaller losses than at 10 bp.** In the same markets, the pooled loss at T-small is about 30–60% of the loss at
  10 bp: rational_medium −0.30 against −1.06 bp, rational_strong −1.86 against −3.23 bp.
- **TWAP's cost under rational predators** rises by less than 1 bp in every market (at most +0.80 bp).
- **The aggressive arm** raises TWAP's cost by 1.3–2.8 bp in 5 of the 6 markets, but loses 0.65–12.5 bp of order value
  doing it. It harms TWAP at a loss, so this is not profitable predation.

## 3. Tables

Generated by the analysis script (`analysis/tables.md`) and pasted unchanged.

### R1

| Regime | (a) cells where keeping the 10 bp best costs ≥ 0.5 bp (need 12 of 24) | (a) mean keep cost, bp | (b) regret at 10 bp → regime, bp | (b) rise, bp (need ≥ 1.0) | (b) rise, market-only interval | markets rising / rising ≥ 1 bp | Met |
|---|---|---|---|---|---|---|---|
| 10 bp (ref) | 0 [0, 0] | -0.40 [-2.24, -0.42] | 0.81 → 0.81 | 0.00 [0.00, 0.00] | [0.00, 0.00] | 0 / 0 of 12 | reference (not judged) |
| T-large 4.33 bp | 0 [0, 4] | -0.62 [-2.76, 0.10] | 0.81 → 0.80 | -0.00 [-1.16, 1.35] | [-0.82, 0.52] | 9 / 0 of 12 | not met |
| T-medium 0.99 bp | 3 [0, 6] | -0.07 [-2.11, 0.10] | 0.81 → 1.74 | 0.93 [-0.38, 2.31] | [0.34, 1.66] | 11 / 2 of 12 | not met |
| T-small 0.30 bp | 3 [0, 8] | 0.13 [-1.67, 0.46] | 0.81 → 1.98 | 1.17 [0.03, 2.61] | [0.73, 1.66] | 12 / 7 of 12 | **met** |

### R2 (15%, spread-only costs; fee setting alongside, not deciding)

| Regime | Spread, bp: median (range) | Arm | (a) pooled P&L against TWAP, bp | with 0.3 bp fee | (b) markets with TWAP rise ≥ 1 bp (need 8 of 12) | mean TWAP rise, bp | Passes |
|---|---|---|---|---|---|---|---|
| 10 bp (ref) | 10.5 (10.1–12.4) | rational_medium | -0.75 [-1.12, -0.41] | -0.85 [-1.24, -0.47] | 0 | -0.12 [-0.98, 0.27] | reference (not judged) |
| 10 bp (ref) | 10.5 (10.1–12.4) | rational_strong | -2.15 [-3.20, -1.19] | -2.35 [-3.46, -1.31] | 2 | 0.31 [-0.41, 0.80] | reference (not judged) |
| T-large 4.33 bp | 5.2 (4.6–7.8) | rational_medium | -0.53 [-0.78, -0.29] | -0.65 [-0.95, -0.36] | 1 | 0.55 [0.00, 1.80] | no |
| T-large 4.33 bp | 5.2 (4.6–7.8) | rational_strong | -1.74 [-2.62, -0.95] | -1.98 [-2.92, -1.11] | 2 | 0.41 [-1.02, 1.32] | no |
| T-medium 0.99 bp | 2.6 (1.3–4.9) | rational_medium | -0.29 [-0.44, -0.15] | -0.42 [-0.61, -0.24] | 0 | -0.27 [-1.66, 0.28] | no |
| T-medium 0.99 bp | 2.6 (1.3–4.9) | rational_strong | -1.45 [-2.17, -0.78] | -1.71 [-2.50, -0.95] | 1 | 0.24 [-0.96, 0.84] | no |
| T-small 0.30 bp | 2.2 (0.6–4.5) | rational_medium | -0.23 [-0.37, -0.11] | -0.36 [-0.54, -0.19] | 0 | 0.03 [-0.51, 0.30] | no |
| T-small 0.30 bp | 2.2 (0.6–4.5) | rational_strong | -1.17 [-1.85, -0.60] | -1.43 [-2.16, -0.76] | 0 | 0.19 [-0.49, 0.52] | no |

### Agent-mix T-small markets, per market, 15% (descriptive)

Spread and top of book: check-seed calibration episodes (48 seeds). Intervals per market: seeds only. Pooled rows: market bootstrap within the group.

| Market | Spread, bp | Top of book / 10-min volume | Arm | TWAP trigger rate | P&L against TWAP, bp | with fee | TWAP cost rise, bp | Same market at 10 bp: P&L, bp (spread bp) |
|---|---|---|---|---|---|---|---|---|
| XST_a06 | 1.17 | 0.0098 | rational_medium | 1.00 | -0.23 [-0.37, -0.10] | -0.43 | 0.09 [-0.14, 0.28] | -1.10 (10.6) |
| XST_a06 | 1.17 | 0.0098 | rational_strong | 1.00 | -1.81 [-2.59, -1.12] | -2.28 | 0.74 [0.54, 0.95] | -3.66 (10.6) |
| XST_a06 | 1.17 | 0.0098 | aggressive_strong | 1.00 | -4.35 [-7.42, -1.00] | -4.68 | 2.79 [2.37, 3.22] | -9.98 (10.6) |
| XST_a08 | 0.64 | 0.0111 | rational_medium | 1.00 | -0.07 [-0.15, 0.00] | -0.27 | 0.16 [0.02, 0.31] | -0.76 (10.2) |
| XST_a08 | 0.64 | 0.0111 | rational_strong | 1.00 | -0.53 [-1.09, -0.09] | -0.92 | 0.61 [0.40, 0.83] | -2.76 (10.2) |
| XST_a08 | 0.64 | 0.0111 | aggressive_strong | 1.00 | -0.65 [-2.83, 1.59] | -1.11 | 2.10 [1.71, 2.49] | -7.35 (10.2) |
| XST_a09 | 0.94 | 0.0074 | rational_medium | 1.00 | -0.48 [-0.68, -0.31] | -0.71 | 0.24 [0.14, 0.35] | -1.51 (10.4) |
| XST_a09 | 0.94 | 0.0074 | rational_strong | 1.00 | -2.05 [-2.89, -1.34] | -2.47 | 0.70 [0.55, 0.86] | -4.13 (10.4) |
| XST_a09 | 0.94 | 0.0074 | aggressive_strong | 1.00 | -3.67 [-6.24, -1.20] | -4.00 | 1.31 [1.15, 1.48] | -8.41 (10.4) |
| XST_a10 | 3.62 | 0.0045 | rational_medium | 0.99 | -0.36 [-0.83, -0.01] | -0.52 | -0.91 [-4.35, 1.80] | -1.10 (12.4) |
| XST_a10 | 3.62 | 0.0045 | rational_strong | 0.99 | -3.26 [-5.01, -1.57] | -3.57 | -1.69 [-4.99, 1.13] | -3.20 (12.4) |
| XST_a10 | 3.62 | 0.0045 | aggressive_strong | 1.00 | -12.48 [-17.41, -7.31] | -12.75 | -1.23 [-6.07, 3.33] | -13.16 (12.4) |
| XST_a12 | 1.12 | 0.0088 | rational_medium | 1.00 | -0.30 [-0.45, -0.15] | -0.54 | 0.36 [0.12, 0.62] | -0.88 (10.5) |
| XST_a12 | 1.12 | 0.0088 | rational_strong | 1.00 | -1.76 [-2.73, -1.01] | -2.20 | 0.80 [0.47, 1.15] | -3.33 (10.5) |
| XST_a12 | 1.12 | 0.0088 | aggressive_strong | 1.00 | -4.06 [-7.41, -0.71] | -4.38 | 2.76 [2.28, 3.25] | -9.82 (10.5) |
| XST_a13 | 1.04 | 0.0093 | rational_medium | 1.00 | -0.39 [-0.54, -0.24] | -0.62 | 0.17 [0.05, 0.30] | -1.03 (10.5) |
| XST_a13 | 1.04 | 0.0093 | rational_strong | 1.00 | -1.77 [-2.36, -1.21] | -2.18 | 0.55 [0.38, 0.73] | -2.27 (10.5) |
| XST_a13 | 1.04 | 0.0093 | aggressive_strong | 1.00 | -3.85 [-5.87, -1.73] | -4.18 | 1.35 [1.16, 1.55] | -8.72 (10.5) |
| *(latent market with top of book ≤ 0.0121:)* | | | | | | | | |
| XST_l04 | 4.52 | 0.0104 | rational_medium | 1.00 | -0.27 [-0.40, -0.16] | -0.43 | 0.04 [-0.10, 0.15] | -0.95 (11.3) |
| XST_l04 | 4.52 | 0.0104 | rational_strong | 1.00 | -1.20 [-1.59, -0.84] | -1.52 | 0.25 [0.09, 0.38] | -2.52 (11.3) |
| XST_l04 | 4.52 | 0.0104 | aggressive_strong | 1.00 | -6.60 [-9.14, -3.82] | -6.94 | 1.04 [0.86, 1.20] | -9.39 (11.3) |
| **Pooled, six agent-mix** | 1.1 (0.6–3.6) | | rational_medium | 1.00 | -0.30 [-0.47, -0.16] | -0.51 | 0.02 [-0.97, 0.55]; 0 of 6 ≥ 1 bp | -1.06 [-1.38, -0.78] |
| **Pooled, six agent-mix** | 1.1 (0.6–3.6) | | rational_strong | 1.00 | -1.86 [-2.74, -1.15] | -2.27 | 0.29 [-1.06, 0.83]; 0 of 6 ≥ 1 bp | -3.23 [-4.29, -2.25] |
| **Pooled, six agent-mix** | 1.1 (0.6–3.6) | | aggressive_strong | 1.00 | -4.84 [-8.57, -1.92] | -5.18 | 1.51 [-0.46, 2.57]; 5 of 6 ≥ 1 bp | -9.57 [-12.00, -7.50] |
| **Pooled, top of book ≤ 0.0121 (six agent-mix + XST_l04)** | 1.1 (0.6–4.5) | | rational_medium | 1.00 | -0.30 [-0.45, -0.17] | -0.50 | 0.02 [-0.86, 0.48]; 0 of 7 ≥ 1 bp | -1.05 [-1.33, -0.79] |
| **Pooled, top of book ≤ 0.0121 (six agent-mix + XST_l04)** | 1.1 (0.6–4.5) | | rational_strong | 1.00 | -1.77 [-2.58, -1.14] | -2.16 | 0.28 [-0.81, 0.77]; 0 of 7 ≥ 1 bp | -3.12 [-4.11, -2.21] |
| **Pooled, top of book ≤ 0.0121 (six agent-mix + XST_l04)** | 1.1 (0.6–4.5) | | aggressive_strong | 1.00 | -5.09 [-8.42, -2.48] | -5.43 | 1.45 [-0.23, 2.38]; 6 of 7 ≥ 1 bp | -9.55 [-11.70, -7.66] |

### (i) Always-TWAP regret and the best strategy

| Regime | Size | Regret, cross-fitted, bp [plan interval] [market-only] | Change vs 10 bp, bp [plan] [market-only] | Regret, in-sample, bp | Most frequent best (markets of 12) | Cells whose best differs from 10 bp | Randomised TWAP minus TWAP, bp |
|---|---|---|---|---|---|---|---|
| 10 bp (ref) | 5% | 0.84 [-1.53, 1.48] [0.29, 1.41] | — | 1.41 | P6_signal_reversal (8) | — of 12 | 0.24 [-0.37, 1.97] |
| 10 bp (ref) | 15% | 0.78 [-0.67, 1.17] [0.37, 1.21] | — | 1.00 | P6_signal_reversal (9) | — of 12 | 0.40 [-0.13, 1.27] |
| T-large 4.33 bp | 5% | 0.95 [-1.30, 2.11] [0.28, 1.50] | 0.12 [-1.15, 2.23] [-0.44, 0.58] | 1.63 | P6_signal_reversal (9) | 4 of 12 | 0.43 [-0.14, 1.67] |
| T-large 4.33 bp | 15% | 0.65 [-1.60, 1.83] [-0.41, 1.38] | -0.13 [-2.11, 1.42] [-1.45, 0.76] | 1.53 | P6_signal_reversal (10) | 1 of 12 | 0.76 [-0.23, 3.15] |
| T-medium 0.99 bp | 5% | 1.76 [-0.81, 2.63] [0.99, 2.73] | 0.92 [-0.70, 2.81] [0.21, 1.62] | 2.04 | P6_signal_reversal (10) | 3 of 12 | 0.60 [-0.33, 3.65] |
| T-medium 0.99 bp | 15% | 1.73 [-0.64, 3.42] [0.87, 2.89] | 0.95 [-0.90, 2.97] [0.29, 1.80] | 1.84 | P6_signal_reversal (10) | 1 of 12 | 0.61 [-0.04, 2.18] |
| T-small 0.30 bp | 5% | 2.16 [-0.52, 2.57] [1.55, 2.81] | 1.32 [-0.29, 2.79] [0.83, 1.84] | 2.20 | P6_signal_reversal (9) | 3 of 12 | 0.03 [-0.34, 0.36] |
| T-small 0.30 bp | 15% | 1.81 [-0.01, 3.86] [1.20, 2.48] | 1.03 [-0.39, 3.58] [0.60, 1.51] | 2.07 | P6_signal_reversal (10) | 3 of 12 | 0.27 [-1.50, 1.99] |

### (ii) Predator, 15%, all 12 markets

| Regime | Spread, bp | Arm | Trigger rate: TWAP / rand. TWAP / others | P&L against TWAP, bp | with fee | P&L against rand. TWAP, bp | TWAP cost rise, bp | Rand. TWAP cost rise, bp | Markets TWAP rise ≥ 1 bp |
|---|---|---|---|---|---|---|---|---|---|
| 10 bp (ref) | 10.5 (10.1–12.4) | aggressive_strong | 0.67 / 0.04 / 0.12 | -6.28 [-8.95, -3.59] | -6.51 | -0.13 [-0.28, -0.03] | 1.04 [0.43, 1.70] | -0.17 [-1.17, 0.44] | 6 |
| 10 bp (ref) | 10.5 (10.1–12.4) | rational_medium | 0.67 / 0.04 / 0.12 | -0.75 [-1.12, -0.41] | -0.85 | -0.01 [-0.04, -0.00] | -0.12 [-0.98, 0.27] | -0.37 [-1.69, 0.07] | 0 |
| 10 bp (ref) | 10.5 (10.1–12.4) | rational_strong | 0.67 / 0.04 / 0.12 | -2.15 [-3.20, -1.19] | -2.35 | -0.03 [-0.08, -0.00] | 0.31 [-0.41, 0.80] | -0.25 [-1.30, 0.14] | 2 |
| T-large 4.33 bp | 5.2 (4.6–7.8) | aggressive_strong | 0.67 / 0.04 / 0.05 | -5.41 [-8.12, -2.90] | -5.63 | -0.08 [-0.20, -0.00] | 1.37 [-0.55, 3.13] | -0.13 [-2.38, 1.08] | 6 |
| T-large 4.33 bp | 5.2 (4.6–7.8) | rational_medium | 0.67 / 0.04 / 0.05 | -0.53 [-0.78, -0.29] | -0.65 | -0.01 [-0.03, -0.00] | 0.55 [0.00, 1.80] | 0.29 [-0.06, 1.19] | 1 |
| T-large 4.33 bp | 5.2 (4.6–7.8) | rational_strong | 0.68 / 0.04 / 0.05 | -1.74 [-2.62, -0.95] | -1.98 | -0.02 [-0.05, 0.00] | 0.41 [-1.02, 1.32] | -0.33 [-2.44, 0.43] | 2 |
| T-medium 0.99 bp | 2.6 (1.3–4.9) | aggressive_strong | 0.67 / 0.04 / 0.04 | -3.39 [-5.61, -1.25] | -3.61 | -0.01 [-0.13, 0.24] | 1.15 [0.16, 2.29] | -0.38 [-1.94, 0.34] | 7 |
| T-medium 0.99 bp | 2.6 (1.3–4.9) | rational_medium | 0.68 / 0.04 / 0.04 | -0.29 [-0.44, -0.15] | -0.42 | -0.01 [-0.02, 0.00] | -0.27 [-1.66, 0.28] | -0.35 [-1.88, 0.33] | 0 |
| T-medium 0.99 bp | 2.6 (1.3–4.9) | rational_strong | 0.68 / 0.04 / 0.04 | -1.45 [-2.17, -0.78] | -1.71 | -0.02 [-0.05, 0.00] | 0.24 [-0.96, 0.84] | -0.52 [-2.16, 0.06] | 1 |
| T-small 0.30 bp | 2.2 (0.6–4.5) | aggressive_strong | 0.68 / 0.03 / 0.04 | -3.36 [-5.71, -1.37] | -3.59 | -0.06 [-0.17, 0.00] | 0.90 [-0.07, 1.65] | -0.44 [-1.99, 0.04] | 6 |
| T-small 0.30 bp | 2.2 (0.6–4.5) | rational_medium | 0.68 / 0.04 / 0.04 | -0.23 [-0.37, -0.11] | -0.36 | -0.00 [-0.02, 0.00] | 0.03 [-0.51, 0.30] | -0.42 [-2.01, 0.08] | 0 |
| T-small 0.30 bp | 2.2 (0.6–4.5) | rational_strong | 0.68 / 0.03 / 0.04 | -1.17 [-1.85, -0.60] | -1.43 | -0.01 [-0.03, 0.00] | 0.19 [-0.49, 0.52] | -0.57 [-2.45, 0.04] | 0 |

### (ii) Predator, 5%, all 12 markets

| Regime | Spread, bp | Arm | Trigger rate: TWAP / rand. TWAP / others | P&L against TWAP, bp | with fee | P&L against rand. TWAP, bp | TWAP cost rise, bp | Rand. TWAP cost rise, bp | Markets TWAP rise ≥ 1 bp |
|---|---|---|---|---|---|---|---|---|---|
| 10 bp (ref) | 10.5 (10.1–12.4) | aggressive_strong | 0.34 / 0.05 / 0.14 | -3.06 [-6.42, -0.48] | -3.22 | -0.33 [-0.90, -0.02] | -0.01 [-0.70, 0.36] | -0.09 [-0.76, 0.30] | 0 |
| 10 bp (ref) | 10.5 (10.1–12.4) | rational_medium | 0.34 / 0.05 / 0.14 | -0.28 [-0.58, -0.06] | -0.31 | -0.04 [-0.11, 0.00] | 0.16 [-0.63, 1.46] | -0.10 [-0.69, 0.20] | 1 |
| 10 bp (ref) | 10.5 (10.1–12.4) | rational_strong | 0.35 / 0.05 / 0.14 | -0.64 [-1.40, -0.11] | -0.71 | -0.09 [-0.28, 0.00] | -0.01 [-0.57, 0.40] | -0.31 [-1.61, 0.10] | 0 |
| T-large 4.33 bp | 5.2 (4.6–7.8) | aggressive_strong | 0.38 / 0.05 / 0.08 | -2.84 [-5.64, -0.50] | -3.05 | -0.20 [-0.73, 0.05] | 0.75 [-0.83, 2.86] | 0.46 [-0.93, 2.35] | 4 |
| T-large 4.33 bp | 5.2 (4.6–7.8) | rational_medium | 0.38 / 0.05 / 0.08 | -0.18 [-0.34, -0.05] | -0.23 | -0.03 [-0.09, 0.00] | 0.46 [-0.07, 2.22] | 0.28 [-0.06, 1.23] | 1 |
| T-large 4.33 bp | 5.2 (4.6–7.8) | rational_strong | 0.38 / 0.05 / 0.08 | -0.47 [-0.92, -0.12] | -0.57 | -0.06 [-0.23, 0.01] | 0.11 [-1.13, 1.61] | 0.05 [-1.00, 1.18] | 1 |
| T-medium 0.99 bp | 2.6 (1.3–4.9) | aggressive_strong | 0.36 / 0.05 / 0.08 | -1.42 [-3.63, 0.30] | -1.62 | -0.26 [-1.12, 0.05] | -0.37 [-2.64, 0.62] | -1.01 [-4.75, 0.06] | 2 |
| T-medium 0.99 bp | 2.6 (1.3–4.9) | rational_medium | 0.36 / 0.05 / 0.08 | -0.12 [-0.23, -0.03] | -0.17 | -0.01 [-0.04, 0.00] | -1.02 [-4.05, 0.10] | -0.27 [-1.49, 0.32] | 0 |
| T-medium 0.99 bp | 2.6 (1.3–4.9) | rational_strong | 0.36 / 0.05 / 0.08 | -0.30 [-0.58, -0.08] | -0.41 | -0.02 [-0.10, 0.01] | -0.43 [-2.35, 0.21] | -0.95 [-4.65, 0.06] | 0 |
| T-small 0.30 bp | 2.2 (0.6–4.5) | aggressive_strong | 0.38 / 0.05 / 0.06 | -1.02 [-2.96, 0.19] | -1.18 | -0.16 [-0.55, 0.06] | 0.36 [-0.36, 1.42] | -0.23 [-1.26, 0.21] | 2 |
| T-small 0.30 bp | 2.2 (0.6–4.5) | rational_medium | 0.39 / 0.05 / 0.07 | -0.08 [-0.17, -0.01] | -0.13 | -0.01 [-0.05, 0.01] | -0.00 [-0.49, 0.56] | 0.11 [-0.24, 0.68] | 0 |
| T-small 0.30 bp | 2.2 (0.6–4.5) | rational_strong | 0.39 / 0.05 / 0.07 | -0.18 [-0.37, -0.03] | -0.27 | -0.03 [-0.11, 0.01] | -0.08 [-0.73, 0.39] | -0.08 [-0.60, 0.26] | 0 |

### (iii) S3 and S4 at 30 s against the real-stock Split A group medians (C-filtered, whole day)

| Regime | Family | S3, bp per unit: median (range) over 6 markets | Real group S3 median [95%] | S4, bp: median (range) | Real group S4 median [95%] | Markets with S3 > 0 | Markets with S4 < 0 |
|---|---|---|---|---|---|---|---|
| 10 bp (ref) | agent-mix | 5.390 (3.313 to 9.143) | — | -2.025 (-3.990 to -1.169) | — | 6 | 6 |
| 10 bp (ref) | latent | 0.281 (-0.259 to 1.712) | — | -0.633 (-1.441 to -0.071) | — | 5 | 6 |
| T-large 4.33 bp | agent-mix | 3.590 (2.256 to 7.546) | 0.477 [0.419, 0.534] (large, n = 330) | -2.186 (-4.153 to -1.072) | -0.143 [-0.158, -0.134] | 6 | 6 |
| T-large 4.33 bp | latent | 0.836 (-0.028 to 2.355) | 0.477 [0.419, 0.534] (large, n = 330) | -1.112 (-2.127 to -0.217) | -0.143 [-0.158, -0.134] | 5 | 6 |
| T-medium 0.99 bp | agent-mix | 2.965 (1.913 to 6.389) | 0.226 [0.197, 0.254] (medium, n = 94) | -2.805 (-4.692 to -1.375) | -0.094 [-0.120, -0.079] | 6 | 6 |
| T-medium 0.99 bp | latent | 1.020 (0.109 to 2.430) | 0.226 [0.197, 0.254] (medium, n = 94) | -1.362 (-2.325 to -0.288) | -0.094 [-0.120, -0.079] | 6 | 6 |
| T-small 0.30 bp | agent-mix | 2.892 (2.149 to 6.291) | 0.188 [0.070, 0.283] (small, n = 15) | -3.170 (-5.201 to -1.826) | -0.059 [-0.141, -0.006] | 6 | 6 |
| T-small 0.30 bp | latent | 1.053 (0.204 to 2.481) | 0.188 [0.070, 0.283] (small, n = 15) | -1.439 (-2.514 to -0.380) | -0.059 [-0.141, -0.006] | 6 | 6 |

### (iv) Gap sensitivity, T-small, off arm

| Market | No-gap variance check | Depth per bp: native → no gaps | Spread, bp: native → no gaps | Size | TWAP regret, cross-fitted: native → no gaps | Best: native → no gaps |
|---|---|---|---|---|---|---|
| XST_l01 | passes | 197 → 184 | 2.46 → 2.01 | 5% | 1.60 → 1.82 | P6_signal_reversal → P6_signal_reversal |
| XST_l01 | passes | 197 → 184 | 2.46 → 2.01 | 15% | 1.13 → 1.37 | P6_signal_reversal → P6_signal_reversal |
| XST_l02 | passes | 141 → 133 | 3.08 → 2.03 | 5% | 0.64 → 0.87 | P5_liquidity → P5_liquidity |
| XST_l02 | passes | 141 → 133 | 3.08 → 2.03 | 15% | -0.02 → 0.47 | P5_liquidity → P5_liquidity |
| XST_l03 | passes | 198 → 185 | 1.95 → 1.69 | 5% | 1.90 → 2.08 | P6_signal_reversal → P6_signal_reversal |
| XST_l03 | passes | 198 → 185 | 1.95 → 1.69 | 15% | 1.35 → 1.48 | P6_signal_reversal → P6_signal_reversal |
| XST_l04 | passes | 125 → 109 | 4.52 → 3.12 | 5% | 0.66 → 1.95 | P5_liquidity → P6_signal_reversal |
| XST_l04 | passes | 125 → 109 | 4.52 → 3.12 | 15% | 0.73 → 1.86 | P6_signal_reversal → P6_signal_reversal |
| XST_l05 | passes | 163 → 142 | 3.05 → 2.78 | 5% | 1.65 → 2.93 | P5_liquidity → P6_signal_reversal |
| XST_l05 | passes | 163 → 142 | 3.05 → 2.78 | 15% | 1.35 → 2.37 | P6_signal_reversal → P6_signal_reversal |
| XST_l06 | passes | 131 → 112 | 3.52 → 2.89 | 5% | 2.32 → 3.09 | P6_signal_reversal → P6_signal_reversal |
| XST_l06 | passes | 131 → 112 | 3.52 → 2.89 | 15% | 2.01 → 2.70 | P6_signal_reversal → P6_signal_reversal |
| XST_a06 | fails (uncalibrated) | 108 → 79 | 1.17 → 0.58 | 5% | 2.77 → 1.06 | P6_signal_reversal → P6_signal_reversal |
| XST_a06 | fails (uncalibrated) | 108 → 79 | 1.17 → 0.58 | 15% | 2.32 → 0.32 | P6_signal_reversal → P6_signal_reversal |
| XST_a08 | fails (uncalibrated) | 151 → 135 | 0.64 → 0.52 | 5% | 2.52 → 3.60 | P6_signal_reversal → P6_signal_reversal |
| XST_a08 | fails (uncalibrated) | 151 → 135 | 0.64 → 0.52 | 15% | 2.51 → 3.11 | P6_signal_reversal → P6_signal_reversal |
| XST_a09 | fails (uncalibrated) | 146 → 112 | 0.94 → 0.59 | 5% | 1.80 → 1.09 | P6_signal_reversal → P6_signal_reversal |
| XST_a09 | fails (uncalibrated) | 146 → 112 | 0.94 → 0.59 | 15% | 1.62 → 0.53 | P6_signal_reversal → P6_signal_reversal |
| XST_a10 | fails (uncalibrated) | 100 → 87 | 3.62 → 0.58 | 5% | 4.74 → 0.48 | P6_signal_reversal → P6_signal_reversal |
| XST_a10 | fails (uncalibrated) | 100 → 87 | 3.62 → 0.58 | 15% | 4.71 → 1.24 | P1_immediate → P7_risk_0.5 |
| XST_a12 | fails (uncalibrated) | 128 → 105 | 1.12 → 0.60 | 5% | 3.60 → 3.13 | P6_signal_reversal → P6_signal_reversal |
| XST_a12 | fails (uncalibrated) | 128 → 105 | 1.12 → 0.60 | 15% | 2.54 → 2.33 | P6_signal_reversal → P6_signal_reversal |
| XST_a13 | fails (uncalibrated) | 117 → 83 | 1.04 → 0.55 | 5% | 1.67 → 0.27 | P6_signal_reversal → P2_front_b4 |
| XST_a13 | fails (uncalibrated) | 117 → 83 | 1.04 → 0.55 | 15% | 1.42 → 0.02 | P6_signal_reversal → P2_front_b2 |

Summary over the six calibrated (latent) markets, market bootstrap:

| Size | Quantity | Value [95%] |
|---|---|---|
| 5% | twap_regret_crossfit_bps: no gaps minus native | 0.66 [-0.83, 1.60] |
| 5% | twap_cost_bps: no gaps minus native | -0.46 [-0.95, -0.05] |
| 15% | twap_regret_crossfit_bps: no gaps minus native | 0.61 [-0.44, 1.40] |
| 15% | twap_cost_bps: no gaps minus native | -0.71 [-1.32, -0.21] |

### Reading tables (iii) and (iv)

**S3/S4, table (iii).** In every regime, these markets continue far more strongly than real stocks.
- **Size of the gap.**
  - Simulated S4 (P6 minus TWAP, with no impact) is −1.4 to −3.2 bp in the family medians.
  - The real Split A medians are −0.06 to −0.14 bp.
  - So the simulated values are 8–50 times larger.
- **Direction with tick size.** S4 becomes more negative as the tick shrinks, in both families:
  - agent mix: −2.0 bp at 10 bp, −3.2 bp at T-small;
  - latent: −0.6 bp at 10 bp, −1.4 bp at T-small.
- **Link to R1.** This matches what R1(b) picked up: the signal-driven best strategy (P6_signal_reversal) gains on TWAP
  as the grid gets finer.
- **What it means for the R1 result.** It depends on a continuation that real small-tick stocks show only weakly (real
  S4 −0.06 [−0.14, −0.01] bp, n = 15). It should be read as a property of these generators at fine ticks, not as
  evidence about real small-tick stocks.
- **Consistency check.** The re-run check episodes reproduce the calibration spreads within 1.5%.

**Gap sensitivity, table (iv).**
- **Latent, the six calibrated markets.** With no gaps, TWAP's cost is 0.5–0.7 bp lower. Its cross-fitted regret is
  0.6–0.7 bp higher, but the intervals include 0. The best strategy changes in 2 of 12 cells, both from P5_liquidity to
  P6_signal_reversal.
- **Agent mix (uncalibrated).** Variance under no gaps is 0.05–0.82 of target, so these rows are shown but not
  summarised.

**Correction to the run record (adbf469).**
- The record says latent no-gap depth per bp is "1.1–1.2 times native". That ratio was taken against the **reference**
  depth, not native T-small. Against native T-small, no-gap depth per bp is 0.87–0.94 times as large: 184 against 197
  in XST_l01, and 109 against 125 in XST_l04.
- So contiguous placement did not raise depth per bp in these markets, contrary to the plan's expectation (section 4).
  - It does remove gaps and narrows the spread (latent median about 3.1 to 2.4 bp).
  - The variance re-match raised `fund_vol` by 7–23%.
- The committed record is left unchanged; this report supersedes that sentence.


## 4. LaTeX rows for Table `tab:robust`

The table `tab:robust` was not found in any branch of this repository or in the manuscript clone. The rows below follow
the format described (Extension, Quantity, Value), with the block headed "Small-tick markets". The file is
`results/simrel/small_tick_pilot/analysis/tab_robust_small_tick.tex`.

```latex
\multicolumn{3}{l}{\emph{Small-tick markets}} \\
Small-tick markets & Markets; ticks & 12 (6 agent-mix, 6 latent); 10, 4.33, 0.99, 0.30 bp \\
 & Always-TWAP regret, cross-fitted (bp), 10 bp $\to$ 0.30 bp & 0.81 $\to$ 0.80 $\to$ 1.74 $\to$ 1.98 \\
 & Rise in regret over 10 bp (rule: $\geq 1$ bp), T-large / medium / small & 0.00 [$-$1.16, 1.35] / 0.93 [$-$0.38, 2.31] / 1.17 [0.03, 2.61] \\
 & Cells where keeping the 10 bp best costs $\geq 0.5$ bp (rule: 12 of 24) & 0 / 3 / 3 of 24 \\
 & Rational medium P\&L against TWAP, 15\% (bp), T-large / medium / small & $-$0.53 / $-$0.29 / $-$0.23 (with 0.3 bp fee: $-$0.65 / $-$0.42 / $-$0.36) \\
 & Markets where TWAP's cost rises $\geq 1$ bp (medium; rule: 8 of 12) & 1 / 0 / 0 \\
 & Rational strong P\&L against TWAP, 15\% (bp), T-large / medium / small & $-$1.74 / $-$1.45 / $-$1.17 (with 0.3 bp fee: $-$1.98 / $-$1.71 / $-$1.43) \\
 & Markets where TWAP's cost rises $\geq 1$ bp (strong; rule: 8 of 12) & 2 / 1 / 0 \\
 & R1 (TWAP's standing depends on tick) & met in T-small, criterion (b); not met elsewhere \\
 & R2 (predation pays at small tick) & not met in any regime \\
```

## 5. Figure

`results/simrel/small_tick_pilot/fig_small_tick.pdf`, 6.0 × 2.5 in, in the paper's figure style (serif, Okabe-Ito).
- **(a)** Always-TWAP regret, cross-fitted, by regime from 10 bp to T-small, for sizes 5% and 15%.
- **(b)** Rational-predator P&L against TWAP at 15%, medium and strong arms.

Both panels show means over the 12 markets with the plan's 95% intervals.

## 6. Deviations from the committed plan

**Already fixed in the addenda before the runs:**
1. **L dropped** (addendum 2). It could not be built with a two-sided book at the target top of book. Gone with it:
   - the L gap variant;
   - every L comparison, including S3/S4 against INTC, CSCO and MSFT.

   The pilot tests tick granularity only.
2. **T regimes gated on viability and the variance ratio only** (addendum 1, T2). Spread in bp is reported, not gated.
   The T regimes are a stress test, not calibrated stocks.
3. **`fund_vol` raised by at most 2×** (addendum 1, section 6). Step 2's undocumented 5× kept no market.
4. **Agent mix calibrated under addendum 2** (T regimes only); latent kept its addendum-1 markets. n = 12, and R2(b)
   needs 8.

**Interpretations recorded before any result** (run record, adbf469):

5. **No-gap variant.** Failing its variance check does not exclude a market. The cells still ran, flagged as
   uncalibrated. All six agent-mix no-gap variants failed (ratios 0.05–0.82), so the gap-sensitivity summary covers the
   six latent markets only.
6. **Addendum 2 section 4 corrected.** Agent-mix T-small top of book is at or below the liquid stocks'. The breakdown by
   top of book ≤ 0.0121 was decided on 16 December, before the runs.

**Made in this analysis:**

7. **Bootstrap.** Seeds are resampled within each cross-fit half (0–49 and 50–99), so every resample keeps the plan's
   halves. The plan says only "seeds within each market".
   - For statistics that choose a best strategy, seed resampling adds selection noise, which shifts the bootstrap
     distribution downward. The plan's interval for the reference keep cost even excludes its point estimate (−0.40
     against [−2.24, −0.42]).
   - So market-only intervals, with seeds fixed, are reported next to these statistics as a sensitivity. The rules use
     point estimates, so no verdict depends on either interval.
   - Subgroup intervals (six agent-mix markets; top of book ≤ 0.0121) resample markets within the subgroup, from the
     same stream.
   - The gap summary uses a separate stream (`default_rng(20261220)`), so the rules' draws stay untouched.
8. **Best strategy chosen among all 13 strategies of the run,** including randomised TWAP, as in
   `reactive_pilot_report.e2`. The lambda pilot chose among 12. In no cell is TWAP or randomised TWAP the best.
9. **Fee setting.** 0.3 bp × predator volume / parent quantity. This values every predator fill at the arrival mid
   rather than at its own price. Price moves within an episode are mostly tens of bp and below 300 bp in viable twins.
   That changes the fee by at most a few percent of itself, which is below 0.01 bp here (the fee is 0.1–0.3 bp).
10. **S3/S4 episodes re-run.** The 48 passive episodes per market and regime were run again on the same check seeds
    (40000–40047), with the same worlds and grid, using `reversal_check.passive_job`'s recording loop. The calibration
    cache had stored the mid path only, not the bid, ask and trades that `segment_summary` needs.
    - S4's parent order is 15% of the episodes' mean ten-minute volume (`reversal.parent_qty`), as in Section 7.
    - The real comparison is Split A, C-filtered, whole day.
11. **R2 and R1 at the reference** are shown as descriptive comparisons (the reference against itself), as the plan
    lists.
12. **Detection rate** is `trig_task`: the detector fires on the trader's side during the task. "Others" is the mean
    over the 11 strategies other than TWAP and randomised TWAP.

13. **Run record correction** (section 3, after table (iv)). The record gives latent no-gap depth per bp as 1.1–1.2×
    "native". Against native T-small it is 0.87–0.94×; the 1.1–1.2× is against the reference. The committed record is
    not edited.

**Fallbacks:** none used. 100 seeds in every regime; T-medium kept. Compute: about 4 h 20 min of calibration, 5 h of
main runs and 10 min of S3/S4 episodes, against the 24 h budget.
