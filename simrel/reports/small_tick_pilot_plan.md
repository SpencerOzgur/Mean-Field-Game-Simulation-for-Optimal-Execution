# Small-tick robustness pilot: plan (fixed before any regime run)

Written 16 December 2026 on branch `small-tick-pilot` (taq-xsec with `lambda-family` merged). For paper Section 8
("Robustness to an Adversarial Trader and Permanent Impact").

**Status when this file was written:**
- No generator change, calibration or simulation for this pilot exists.
- Only the calibration targets were computed, from real data on disk (`simrel/exploratory/small_tick_targets.py` →
  `results/simrel/small_tick_pilot/targets/`).
- The repository's 77 tests pass on this branch, including the 15 lambda tests and the 33 predator (reactive) tests.

**What is already known (disclosure).**
- The pilot tests two published results: TWAP is hard to beat (the lambda pilot), and predation against TWAP does not
  pay (predator round 2). Both were obtained at a 10 bp tick and are known to the authors.
- The real-stock S3/S4 values by tick group are also known (`taq_xsec_ticksplit.md`).

**Scope.** No Test A or Test B market, none of the 29 fitted candidates, and no trust rule is used or touched. No WRDS
query is made.

## 1. Question

Do TWAP's two robustness results hold when the reference markets have real-stock tick sizes rather than a 10 bp tick?
1. **Hard to beat:** the best strategy and always-TWAP regret do not change much.
2. **Predation against it is unprofitable.**

## 2. Regimes

| Regime | Tick | Spread | Depth | Gated on | Descriptive only |
|---|---|---|---|---|---|
| Reference | 10 bp (existing, `p0` = 1000) | as generated, 10–14 bp in earlier draws | as generated | viability only | everything |
| T-large | 4.33 bp (`p0` = 2309, tick 4.331 bp) | held in bp at the market's own reference value | depth per bp held at reference | tick, spread in bp, variance ratio | top-of-book size, mid jumps, gaps, depth per bp |
| T-medium | 0.99 bp (`p0` = 10101, tick 0.990 bp) | same | same | same | same |
| T-small | 0.30 bp (`p0` = 33333, tick 0.300 bp) | same | same | same | same |
| L (liquid) | 1.90 bp (`p0` = 5261, tick 1.901 bp) | 1.00 tick (about 1.9 bp) | top of book = 1.21% of ten-minute volume | tick, spread in ticks, top-of-book size, variance ratio | mid jumps, gaps |

**T-regime targets** are the Split A group medians of relative tick: large 4.33, medium 0.99, small 0.30 bp
(`results/simrel/goal2/taq_xsec_ticksplit/groups.csv`, C-filtered). The real groups' median spreads are 3.7, 9.5 and
44.5 ticks, about 16, 9.4 and 13 bp. So holding the spread in bp at the reference level of about 11 bp is close to the
data in every group.

**L-regime targets** are the median over INTC, CSCO and MSFT. Each stock's value is the median over the eight sample days,
09:45–15:45. Sources: `data/taq/*_nbbo.parquet`, `data/taq/*_trades.parquet`, `~/simdata/itch/*.npz`. Values are in
`results/simrel/small_tick_pilot/targets/liquid_targets.csv`.

| | INTC | CSCO | MSFT | L target |
|---|---|---|---|---|
| tick (bp) | 1.90 | 2.12 | 0.72 | **1.90** |
| NBBO spread (ticks, time-weighted) | 1.00 | 1.00 | 1.17 | **1.00** |
| top of book (bid + ask size) / ten-minute volume | 0.0121 | 0.0159 | 0.0026 | **0.0121** |
| mid change at NBBO revisions (shares of nonzero changes): ½ tick / 1 tick / more | 45% / 55% / <0.1% | 43% / 57% / <0.1% | 94% / 6% / <0.1% | descriptive |
| ITCH gap rate (adjacent occupied levels > 1 tick apart, top 10) | 0.000 | 0.000 | 0.0003 | **≈ 0** |

Caveats on the L targets:
- The real top of book is the NBBO, aggregated over exchanges. The simulated book is a single venue.
- MSFT is a medium-tick stock with a much thinner top of book relative to volume. Taking the median of the three makes
  L an INTC/CSCO-like market.

**Why both kinds of regime.** L, not tick size alone, is where predation on order schedules is documented in real
markets: a narrow spread in bp and a thin, queue-like top of book. The T regimes test granularity (a finer price grid)
at a realistic spread, holding everything else fixed.

## 3. Held fixed

- **Agent mechanisms and their parameters, in bp.** This covers fundamental anchoring, trend followers and liquidity
  withdrawal, plus the latent reference price. Every price-denominated parameter is converted with
  k = `p0` / 1000 = 10 bp / tick (section 9). Rates per second and sizes in shares are unchanged.
- **Parent order.** 5% and 15% of the market-regime's own ten-minute volume, measured on its 40 viability twins.
- **600 s mid-return variance in bp².** Matched to the same market's reference version by adjusting the exogenous
  volatility (`fund_vol`), as in the lambda pilot (section 5).

## 4. Gaps between occupied levels

**ITCH-like means no gaps.** The ITCH gap rate is essentially zero (table above). So "ITCH-like" and "no gaps" are the
same setting in this pilot.

**Which setting is primary:**
- **L:** no gaps (contiguous placement, section 9), which matches the data.
- **T regimes:** native placement. Holding depth per bp at the reference level with 100-share lots puts on average less
  than one lot per tick at fine ticks (about 30 shares per tick at 0.30 bp). Gaps are therefore a consequence of the
  design, not a setting. **The small-tick regime has no data behind its gap setting.** Real small-tick stocks also
  trade odd lots, which these generators do not.

**Gap sensitivity (descriptive, off arm only, Run A only):**
- **T-small no-gaps:** contiguous placement. This necessarily raises depth per bp; the achieved depth is reported.
- **L native-gaps:** native placement.
- Each variant is volatility-matched again. It is gated on the variance ratio only, and reported but not judged.

## 5. Markets and calibration gate

**Draws.**
- Parameter stream `numpy default_rng(20261218)`. Not used by any earlier study, on any branch.
- A fixed block of 30 agent-mix designs (`sampled.AM_RANGES`) first, then a fixed block of 30 latent designs
  (`latent.RANGES`). All 60 are drawn up front, so the latent draws do not depend on how many agent-mix draws are
  examined. This is the same design distribution as the earlier pilots.
- Names `XST_aNN` and `XST_lNN`.
- Streams 20261103, 20261106, 20261112, 20261113, 20261120, 20261121 and 20261130 are not touched.

**Seeds.**

| Use | Seeds |
|---|---|
| Viability twins | 2000–2039 |
| Calibration (passive episodes) | 20000–20191 |
| Gate check | 40000–40047 |
| Timing checks | 90000–90009 |
| Evaluation | 0–99 (twin and every strategy on the same seed) |

No calibration or timing seed is an evaluation seed.

**Calibration, in order:**
1. **Viability at the reference** (existing rule): 40 twins; share of failed runs ≤ 0.5; share of twins moving more than
   300 bp ≤ 0.25.
2. **Placement and size, once per family and regime.**
   - T regimes: analytic, through k (section 9), with no free parameter. Checked on the first three viable draws of the
     family.
   - L: a fixed grid over `inside_prob` {0.4, 0.6, 0.8}, `level_p` {0.35, 0.5, 0.7} and `limit_size_mult` {1, 2, 3}, on
     the first three viable draws of the family, calibration seeds, using each market's own `fund_vol`. The setting
     with the smallest sum of squared log-errors against the spread-in-ticks and top-of-book targets is frozen for the
     family before any gate is evaluated.
   - The grid search uses calibration statistics only: tick, spread, top-of-book size and variance, from passive
     episodes on calibration seeds. It never uses a strategy cost, a regret, a detection rate or a predator P&L. No
     strategy or predator is run during calibration.
3. **Volatility matching, per market and regime.** Exactly as in the lambda pilot:
   - Quantity: mean squared 600 s mid change in bp², over overlapping windows 60 s apart, in one-hour passive episodes
     after a 600 s warm-up. Windows moving more than 300 bp are excluded and counted.
   - Search: secant search on `fund_vol` until within 2% on the 192 calibration seeds.
   - Check: ratio and bootstrap 95% interval on the 48 check seeds.
4. **Gate, on the check seeds.**
   - Viability at the regime.
   - Variance ratio: its 95% interval lies inside [0.80, 1.25].
   - T regimes: spread in bp within ±25% of the market's own reference spread (check seeds).
   - L: spread in ticks within ±25% of 1.00 (so at most 1.25), and top of book / ten-minute volume within ±25% of 0.0121
     (so 0.0091 to 0.0151).
   - Tick is exact by construction; the achieved tick is reported.

**Selection.**
- Markets are taken in draw order. A market is kept if it passes the gate in all four non-reference regimes (T-large,
  T-medium, T-small, L), so that every regime is compared with the same markets' reference.
- Drawing stops for a family once 6 markets are kept, and never goes beyond its 30 draws.
- Every failure is reported by regime and reason: not viable, collapse (wild moves), variance not matched, spread,
  top of book.
- If a fallback (section 8) drops T-medium, the requirement becomes passing in T-large, T-small and L.
- **If a family's 30 draws yield fewer than 6 kept markets:** the pilot proceeds with the markets kept, as long as each
  family has at least 4. If either family has fewer than 4, the pilot stops at step 2 and reports. No threshold is
  changed.
- Throughout, n is the number of markets actually used (kept markets of both families).

## 6. Runs

**Run A: strategy comparison (the off arm).**
- Configurations: every kept market × {reference, T-large, T-medium, T-small, L}, plus the two gap variants
  (T-small no-gaps, L native-gaps).
- Sizes 5% and 15%; seeds 0–99.
- Strategies: the reactive strategy set, which is the 12 strategies of `candidate_set` plus `P0r_twap_random`. All share
  the same seeds.
- The reactive wrapper is used at strength 0, which is bit-identical to the base world (existing test).
- True costs come from `episode_metrics` against the unperturbed twin.
- No candidate simulator is fitted.

**Run B: predators.**
- Arms: aggressive_strong, rational_medium and rational_strong (`reactive.ROUND2_ARMS`). Each is unchanged from round 2,
  including its parameters in ticks. aggressive_medium is dropped, as decided. The "off" arm is Run A.
- Run on every kept market in the five primary regimes, sizes 5% and 15%, seeds 0–99.
- Randomised TWAP (`P0r_twap_random`) runs inside every arm.
- Recorded per seed:
  - the detector's trigger rate during the task, for TWAP and for every other strategy;
  - the predator's P&L against each strategy;
  - the predator's traded volume;
  - TWAP's true cost, and its change relative to off.
- **Predator P&L in bp of order value, under two cost settings:**
  - (i) spread only: the P&L as accounted in round 2, at traded prices;
  - (ii) (i) minus an exchange fee of 0.3 bp of value on every predator fill, on both entry and exit, expressed in bp of
    the order's value.
- The predator's tick-denominated settings (`reprice_ticks` = 1, `exit_offset_ticks`, the size-led detector) are kept
  in ticks. Every P&L and cost is reported in bp.

**S3 and S4 (descriptive).** For every kept market and regime: S3 and S4 of the signal rule at 30 s, lot 1, computed
with the Section 7 code (`simrel/metrics/reversal.segment_summary`, with the regime's tick) on the passive check
episodes. They are compared with:
- for the T regimes, the matching Split A group's median (`taq_xsec_ticksplit/split_A.csv`, whole day, C-filtered);
- for L, INTC, CSCO and MSFT (`reversal_check/horizons.csv`).

All per-seed costs and accounts are written to `results/simrel/small_tick_pilot/raw/`, which git ignores and which is
kept after the run.

## 7. Stopping rules (fixed now, before any regime run)

**R1: "TWAP's standing depends on tick".** Judged separately for each of T-large, T-medium, T-small and L, at its
primary setting. R1 is met if, in any regime, at least one of:
- **(a)** in at least half of that regime's market × size cells (kept markets of both families × {5%, 15%}), keeping
  the same market's reference best strategy costs at least 0.5 bp more, cross-fitted, than the regime's best strategy;
- **(b)** cross-fitted always-TWAP regret rises by at least 1.0 bp relative to the reference. The rise is averaged over
  sizes within each market, then over markets.

"Cross-fitted" is the earlier pilots' definition (`lambda_pilot_report.e1`, `reactive_pilot_report`). Seeds 0–49 and
50–99 each choose the best strategy for the other half, and the two out-of-half values are averaged.

**R2: "predation pays at small tick".** The earlier rule's exact criterion (`addendum11_round2_rule.md`, as committed and
as run: (a) **and** (b)), applied per regime at its primary setting. For rational_medium or rational_strong, each judged
separately, at 15%:
- **(a)** the mean predator P&L against TWAP, pooled over the regime's kept markets, is at least 0 bp of order value;
  **and**
- **(b)** the true cost of TWAP rises by at least 1.0 bp relative to off in at least ⌈0.6 n⌉ of the markets actually
  used, where n is the number of markets used (section 5). That was 3 of 5 in the earlier rule; it is 8 if n = 12.

R2 is judged under cost setting (i), spread only. That is the earlier rule's basis, and the setting most favourable to
the predator, so it is the conservative choice for a "predation does not pay" conclusion. The result under setting
(ii), with the 0.3 bp fee, is reported next to it and does not decide R2.

**Conclusion.**
- If neither R1 nor R2 is met in any regime, the conclusion is that TWAP's robustness holds across tick regimes in these
  markets.
- If either is met, it is reported as a regime-dependent limitation: which regime, and which rule. It is reported
  together with what randomised TWAP recovers: its cost and predator P&L against it, against TWAP's, in the same cells.
- Everything else is descriptive: the reference against itself, the gap variants, the 5% size in R2, S3/S4, top of book
  and mid jumps in the T regimes, and the aggressive arm.

**Where these differ from the earlier rules:**
1. **R1 (a) and (b)** are the lambda pilot's rule (a) and (b), with the reference as the baseline and each regime
   judged separately.
   - "Best strategy changes by ≥ 0.5 bp" is implemented as the lambda pilot's "cost of keeping the baseline best".
   - The cross-fit is two-fold and symmetric, as in the earlier pilots' code. A single direction ("first half chooses,
     second half evaluates") is one of the two folds.
   - The lambda pilot had a pre-run exclusion for noisy markets. That exclusion is not used here.
2. **R2:**
   - The earlier rule named five markets and excluded a03. Here the markets are all kept markets of the regime, both
     families.
   - "3 of 5" becomes ⌈0.6 n⌉ of the markets actually used.
   - The cost basis is unchanged (spread only). The 0.3 bp fee setting is new and descriptive only.
   - The earlier rule was a go/no-go for drawing Test R. Here it is a robustness verdict per regime.

## 8. Compute budget and fallback order (fixed now)

**Budget.** 24 hours wall time on 7 processes, for calibration and main runs together.

**Basis.** At a 10 bp tick, one job (twin and every strategy, both sizes) cost 4.6 CPU-seconds in the lambda pilot and
4.2 in predator round 2. A one-hour passive episode cost 0.35 CPU-seconds. The per-event cost rises with the number of
occupied price levels. Assumed multipliers relative to 10 bp: T-large 1.5, T-medium 3, T-small 10, L 2.

**Estimate.**
- Calibration: about 6–7 h. That is about 816 passive episodes per market and regime, plus viability, for about 20
  draws.
  - Draws beyond that, up to 30 per family, add calibration time. That time counts against the same budget and can
    trigger the fallbacks below.
  - To limit it, a draw's regimes are calibrated in a fixed order (L, T-large, T-medium, T-small), and the draw is
    abandoned at its first failing gate. This does not change which markets are kept.
- Runs A and B: 8,400 + 18,000 = 26,400 jobs, about 120 CPU-hours, so about 17 h.
- Total: about 24 h, with the multipliers as the main uncertainty.

**Timing check.** At the end of step 2, after the gate, 3 timing jobs per family, regime and arm type are run on seeds
90000–90002. The projection is made from the measured times.

**Fallback order, applied only if calibration time already used plus the projected main runs exceeds 24 h, and decided
before any evaluation seed is run:**
1. Drop T-medium entirely: Runs A and B, and its R1 and R2 judgement.
2. Reduce seeds from 100 to 60 (seeds 0–59; cross-fit halves 0–29 and 30–59) in the tick regimes, including the T-small
   gap variant. **Never in L or the reference.**
3. If the projection still exceeds 24 h, stop and ask the team.

## 9. Code changes

All changes sit behind new parameters whose defaults reproduce the existing markets exactly.

1. **`reference_worlds/base.py`.**
   - Optional `tick_bp` sets an instance `p0` = round(10⁴ / `tick_bp`). The default leaves the class value 1000.
   - k = `p0` / 1000.
   - `seed_book` places the initial levels at the reference's bp spacing (every round(k)-th tick) when k ≠ 1.
2. **`lob.py`.** New read-only helpers `depth_within(side, ticks)` and `prices_within(side, ticks)`. Existing methods
   are unchanged.
3. **`agent_mix.py` and `latent.py`, when k ≠ 1.**
   - Scaling: `fund_vol` × k; `fund` × k^(−`fund_power`) (the same intensity at the same mispricing in bp); `trend` / k;
     `level_p` → 1 − (1 − `level_p`)^(1/k) (the same placement distance in bp); intensity caps unchanged.
   - Cancel intensity and the cancelled level use the depth within 10k ticks, the same bp range as ten reference ticks,
     instead of ten occupied levels. At k = 1 the old code path runs unchanged.
   - The latent reference drift is scaled the same way.
4. **New parameters, default off.**
   - `limit_size_mult`: an integer multiplier on limit-order lots. Used in L only.
   - `contiguous`: a new limit order's distance behind the best is capped at the first empty tick, so no gap opens
     inside the occupied range. Used in L, and in the T-small no-gaps variant.
5. **Predator (`reactive.py`).** Unchanged. Its P&L in ticks × shares is converted to bp of order value with the
   regime's tick. The conversion is checked against round 2's own conversion at k = 1.
6. **`lambda_world.py`.** Unchanged and unused. Its `WILD_TICKS` and `ticks_per_share` assume 10 bp. The new calibration
   script measures variance and wild moves in bp.
7. **New scripts.** `simrel/experiments/small_tick_pilot.py` (jobs), `small_tick_pilot_calib.py`,
   `small_tick_pilot_run.py` (checkpoints per market × regime × size cell, skips completed cells), and
   `simrel/exploratory/small_tick_pilot_analyse.py`.

**Regression test (step 2, before any calibration).** With default parameters, the following must reproduce the stored
per-seed `is_bps` (and the predator's `pnl` where present) bit for bit:
- lambda pilot `truth.pkl`: arm lam0 of `XLP_pilot_a01`, seeds 0–4, both sizes, all 12 strategies;
- predator round 2 `truth.pkl`: arms off and rational_strong of `XRP_pilot_a01` and `XRP_pilot_l01`, seeds 0–4, both
  sizes, all 14 strategies.

These pickles are in the other clone's `results/simrel/goal2/` and are read only. All 77 repository tests must still
pass. If anything differs, the pilot stops.

## 10. Inference and reporting

- Market bootstrap: resample markets, and seeds within each market, with `default_rng(20261219)`, 2,000 resamples, 95%
  percentile intervals.
- Paired by seed wherever two arms or regimes share seeds. Regimes of one market share evaluation seeds, and so do arms.
- The rules use point estimates. Intervals are reported next to them.
- Analysis: `simrel/exploratory/small_tick_pilot_analyse.py`. Report: `simrel/reports/small_tick_pilot.md`. Figure:
  `fig_small_tick.pdf`.
- Every deviation from this file is listed in the report.
