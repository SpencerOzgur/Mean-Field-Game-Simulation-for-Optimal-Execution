# Small-tick pilot, addendum 2: L dropped, a T-regime pilot on both families (fixed before any further calibration)

Written 16 December 2026 on branch `small-tick-pilot`. Amends:
- `simrel/reports/small_tick_pilot_plan.md` (commit 299514a, SHA-256 5b74577a…);
- `simrel/reports/small_tick_pilot_addendum1.md` (commit 512c9b0, SHA-256 1c29bd4b…).

Where this addendum is silent, those documents hold.

## 1. Why L is dropped

The calibration under addendum 1 is recorded in `simrel/reports/small_tick_pilot_gate_a1.md`.
- **Agent mix:** no grid point gives a two-sided book in all three grid markets. XST_a02 has one side empty at least
  11.5% of the time at every point.
- **Latent:** no grid point reaches the top-of-book band (0.0091–0.0151) with a two-sided book in any grid market.

**What has been seen so far:** calibration statistics only, that is spread, top of book, depth, gaps, sidedness,
variance, viability and wall time. No strategy cost, regret, detection rate or predator P&L has been computed for any
market of this pilot.

**Consequence:** the liquid regime L, where predation on order schedules is documented in real markets, could not be
built in these generators. This is reported as a limitation. The pilot tests tick granularity only.

## 2. Markets

- **Latent** keeps XST_l01 to XST_l06. Each passed viability and variance in T-large, T-medium and T-small under
  addendum 1.
- **Agent mix** is calibrated on the T regimes only, in the same way:
  - Gated on viability and the variance ratio, exactly as addendum 1 section 2 (T2), with `fund_vol` raised by at
    most 2× (addendum 1 section 6).
  - Same 30-draw block (XST_a01 to XST_a30), in draw order. Regime order is T-large, T-medium, T-small, and a draw is
    abandoned at its first failing regime. Drawing stops once 6 markets are kept.
  - Reference viability and reference episodes cached in step 2 are reused (same seeds, same computation).
- **If fewer than 4 agent-mix markets pass:** the pilot runs on latent only, and this is reported.
- **n** is the number of markets used (12 if agent mix keeps 6).

## 3. Runs and rules

**Run A, the off arm.**
- Kept markets × {reference, T-large, T-medium, T-small}, plus one gap variant: T-small with no gaps (contiguous
  placement).
- The gap variant is matched again for variance, gated on the variance ratio only, and descriptive.
- Sizes 5% and 15%; seeds 0–99; the reactive strategy set (12 + `P0r_twap_random`).

**Run B.**
- Arms aggressive_strong, rational_medium and rational_strong.
- Kept markets × {reference, T-large, T-medium, T-small}; sizes 5% and 15%; seeds 0–99.

**Jobs.** 1,700 per market: 500 in Run A and 1,200 in Run B, which is 20,400 for 12 markets. From the measured timings,
that is about 5 h on 7 processes. The budget and fallback order are unchanged (drop T-medium, then 60 seeds in the tick
regimes, never in the reference).

**R1 and R2.** As in the plan and addendum 1, judged separately for T-large, T-medium and T-small at native placement.
- R2 is judged on spread-only costs, with the 0.3 bp fee reported alongside.
- R2 (b) needs at least ⌈0.6 × n⌉ markets (8 if n = 12, 4 if latent only).

**Dropped:** L, its gap variant L with gaps, and every L comparison, including the S3/S4 comparison with INTC, CSCO and
MSFT. For the T regimes, S3/S4 are still compared with the Split A group medians.

## 4. Reporting

- **Spread in bp is reported per regime next to every predator result,** as the market median and range.
- **The T regimes are a stress test, not calibrated stocks.** At the native placement the spread in bp shrinks with the
  tick: T-small is 2.0–4.5 bp in the six latent markets, against 10–11 bp at the reference. That approaches liquid
  stocks' spread (about 1.9 bp, INTC/CSCO median), so the predator's round-trip cost is closer to a liquid market's than
  at the reference.
- **Top of book.** T-small's top of book relative to ten-minute volume is 0.010–0.024 in the latent markets, mostly above
  the liquid stocks' 0.0121; agent-mix values will be reported when measured. In most markets the book at the best
  quote is therefore deeper relative to flow than in liquid stocks.
- **Interpretation:** the T regimes test finer price grids and narrower spreads. They do not reproduce the thin,
  fast-turning queue of a liquid large-tick stock.
