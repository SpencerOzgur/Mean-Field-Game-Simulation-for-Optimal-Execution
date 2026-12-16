# Small-tick pilot, addendum 1: redefined T regimes and an extended L calibration (fixed before any further calibration)

Written 16 December 2026 on branch `small-tick-pilot`. Amends `simrel/reports/small_tick_pilot_plan.md` (commit 299514a,
SHA-256 5b74577a…). Where this addendum is silent, the plan holds.

## 1. Why the design changes

The step 2 calibration gate kept no market: 0 of 30 agent-mix and 0 of 30 latent draws. The record is
`simrel/reports/small_tick_pilot_gate.md`.
- **L:** no market had the target top of book with a healthy two-sided book. The 11 agent-mix markets inside the band
  had one side of the book empty 25–62% of the time.
- **T regimes:** spread in bp fell to 0.09–0.73 of the reference. At the 10 bp reference the spread is about one tick,
  so it is set by the tick, and holding the mechanisms in bp lets it close when the tick shrinks.

**What has been seen so far:** calibration statistics only, that is spread, top of book, depth, gaps, variance,
viability and wall time. No strategy cost, regret, detection rate or predator P&L has been computed for any market of
this pilot. The timing jobs' outputs were discarded unread.

## 2. T regimes (T2): a grid-fineness stress test

- T-large, T-medium and T-small keep their ticks (4.33, 0.99 and 0.30 bp).
- Mechanisms are held in bp through k = `p0` / 1000 (plan section 9), with native placement and no free parameter.
- **Gated on viability and variance ratio only.** Variance is matched as in plan section 5, and the check interval
  must lie inside [0.80, 1.25].
- **Reported, not gated:** spread in bp and in ticks, top of book, mid jumps, gaps and depth per bp.
- **These regimes are not calibrated to real stocks.** Their spread in bp falls below the reference (0.09–0.73 of it in
  the step 2 check), while real small-tick stocks keep spreads of about 9–16 bp.
- A narrower spread lowers a predator's round-trip cost, so for predation these regimes are a harder test than the
  reference, not a realistic one.
- The T-small no-gaps variant is unchanged: off arm only, variance-gated only, descriptive.

## 3. L regime (L1): an extended grid and a two-sided book

**Two new parameters, default off.** As before, the old code path runs at their defaults, and the step 2 regression
test is run again, bit for bit, before any calibration.
- **`limit_size_mult`** may now be 0.25 or 0.5. A limit order of g lots (g geometric, as before) is
  round(100 × g × multiplier) shares; for example 25 g shares at 0.25. Cancels and the initial book use the same
  multiplier. Orders are therefore sub-lot (odd-lot) in size.
- **`market_mult`** multiplies the intensity of noise market orders, and their intensity cap, by the same factor.
  - Agent mix: the noise traders' market orders.
  - Latent: its exogenous market orders.
  - Values ×1.5 and ×2. Sizes per order are unchanged.
  - Fundamentalist and trend-follower intensities and caps are unchanged. **Reason:** those are the mechanisms the pilot
    holds fixed in bp (plan section 3), so only liquidity-neutral noise flow is used to raise volume relative to depth.

**Order sizes.** Only resting limit orders can be odd lots. Market orders and TWAP child orders keep whole 100-share
lots, and the predator's detection rule is unchanged.

**Grid.** The full grid is searched, once per family, on the first three viable draws of the family, using calibration
seeds 20000–20047 and each market's own `fund_vol`.

| Parameter | Values |
|---|---|
| `inside_prob` (agent mix only) | 0.4, 0.6, 0.8 |
| `level_p`, in ticks | 0.35, 0.5, 0.7 |
| `limit_size_mult` | 0.25, 0.5, 1, 2, 3 |
| `market_mult` | 1, 1.5, 2 |

That is 135 points for agent mix and 45 for latent.

**Choice:**
- **Eligible grid points:** each side of the book is empty at most 5% of the time in each of the three markets.
- **Chosen point:** among eligible points, the smallest sum over the three markets of squared log-errors against
  spread in ticks (1.00) and top of book / ten-minute volume (0.0121).
- The choice uses calibration statistics only: tick, spread, top of book, book sidedness and variance. It never uses a
  strategy cost, regret, detection rate or predator P&L. The setting is frozen for the family before any gate.

**L gate (check seeds 40000–40047, after variance matching):**
1. Viability at the regime.
2. Variance-ratio interval inside [0.80, 1.25].
3. Spread ≤ 1.25 ticks.
4. Top of book / ten-minute volume in [0.0091, 0.0151].
5. **New: each side of the book empty at most 5% of the 5 s grid samples.**

The tick is exact by construction. The L gap variant uses the frozen setting with native placement and is variance-gated
only, as before.

## 4. Fallback L3: L on agent mix only

**When it applies.** L3 applies in either of two cases:
1. **At the grid:** no latent grid point has, in at least one of the three grid markets, both
   - top of book in [0.0091, 0.0151], and
   - each side of the book empty at most 5% of the time.
2. **At the gate:** latent passes the grid, but fewer than 4 latent markets pass the gate in all four regimes.

**How the latent gate runs, so that case 2 is possible.**
- If case 1 does not apply, latent draws are processed in draw order until 6 pass all four regimes, or the 30 draws
  run out.
- For latent only, a failed L check does not abandon the draw: the three T regimes are still evaluated.
- If case 2 then applies, the latent markets kept are the first 6 in draw order, or all of them if fewer, that pass
  viability and variance in all three T regimes.

**What it does.**
- L runs on agent-mix markets only, and this is reported.
- Latent markets are still selected on, and run in, the reference and the three T regimes.
- R1 and R2 for L are judged on agent-mix markets only, with n the number of agent-mix markets used.
- If fewer than 4 agent-mix markets pass, the pilot stops and reports.

If L3 does not apply, the plan's rule stands. Under L3, the pilot also stops and reports if fewer than 4 latent markets
pass the T regimes.

## 5. Market selection

- A market is kept if it passes every gated check in every regime that applies to it:
  - all five L checks;
  - viability and the variance ratio in each of T-large, T-medium and T-small.
  - Under L3, latent markets are judged on the T regimes only.
- Same draws (`default_rng(20261218)`, blocks of 30 per family), same draw order, at most 6 kept per family, and no
  more than 30 draws.
- Calibration order is L, T-large, T-medium, T-small. A draw is abandoned at its first failing regime.
- Step 2's cached episodes on the same seeds and settings are reused (reference episodes and twins); they are the same
  computations.
- In each regime, n is the number of markets used in that regime, and R2(b) needs ⌈0.6 n⌉ of them.

## 6. Variance matching

- Secant search on `fund_vol` as in the plan: 192 calibration seeds, 2% tolerance, check interval on the 48 check
  seeds.
- Raising `fund_vol` is allowed, **up to 2 × the market's own value**. A market that needs more fails the variance
  check.
- Step 2 allowed up to 5×, which the plan did not state. No market was kept under that, so nothing depends on it.

## 7. Unchanged

Everything else in the plan stands:
- R1;
- R2, judged on spread-only costs with the 0.3 bp fee reported alongside;
- regimes' ticks, seeds, Runs A and B, S3/S4;
- inference (market bootstrap, `default_rng(20261219)`);
- the 24 h budget and fallback order (drop T-medium, then 60 seeds in the tick regimes, never in L or the reference).

The time already spent in step 2 (1 h 49 min) counts against the budget.
