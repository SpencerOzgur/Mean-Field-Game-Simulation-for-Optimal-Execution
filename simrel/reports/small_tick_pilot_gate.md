# Small-tick pilot, step 2: regression test, calibration gate, timing

Plan: `simrel/reports/small_tick_pilot_plan.md` (commit 299514a, SHA-256 5b74577a…). Run 16 December 2026 on branch
`small-tick-pilot`. **No evaluation seed was run, and no strategy cost or predator P&L was computed.**

**Outcome: 0 of 30 agent-mix and 0 of 30 latent draws pass the gate. Under plan section 5 the pilot stops at step 2.**
No threshold was changed.

## 1. Code changes and regression test

The generator changes (plan section 9) are all behind new parameters whose defaults leave the old code path unchanged.
- `lob.py`: `prices_within`, `depth_within`, `first_gap`, all read-only.
- `base.py`: `set_tick`, plus a `spacing` argument to `seed_book`.
- `agent_mix.py` and `latent.py`: new fields `tick_bp`, `level_p_ticks`, `limit_size_mult` and `contiguous`.

New scripts:
- `simrel/experiments/small_tick_regression.py`
- `simrel/experiments/small_tick_pilot.py`
- `simrel/experiments/small_tick_pilot_calib.py`

**Regression test, bit for bit with default parameters:**
- What was compared:
  - the lambda pilot's lam0 arm on `XLP_pilot_a01`;
  - predator round 2, arms off and rational_strong, on `XRP_pilot_a01` and `XRP_pilot_l01`.
- Coverage: seeds 0–4, both sizes, every strategy and the twin.
- Stored results: the per-seed pickles in the other clone, opened read-only.
- Result: 680 rows and 28,320 fields compared, with 0 differences. Every stored field was compared except wall-clock times.
- Repository tests: 77 of 77 pass.

## 2. L placement grid (frozen before any gate)

The grid search used the first three viable draws of each family. Each grid point ran 48 calibration seeds
(20000–20047) at the markets' own `fund_vol`, and the only quantities used were spread and top of book. The full table
is in `results/simrel/small_tick_pilot/calib/l_grid.csv`.

| Family | Frozen setting | Spread (ticks), mean over 3 | Top of book / ten-minute volume, range over 3 | Sum of squared log-errors |
|---|---|---|---|---|
| agent mix | `inside_prob` 0.8, `level_p` 0.35, size × 1 | 1.08 | 0.016–0.077 | 5.02 |
| latent | `level_p` 0.35, size × 1 (no `inside_prob` in this family) | 1.35 | 0.063–0.102 | 11.14 |

**Even the best grid point is far from the target of 0.0121 (band 0.0091–0.0151).** Every point in the latent family
is outside the band for every market tested.

## 3. Gate results (draw order; each draw stopped at its first failed regime, L being first)

Every draw was viable at the reference: 60 of 60. Every draw failed in L, so T-large, T-medium and T-small were never
reached by the gate. Full table: `calib/gate_log.csv`.

| Family | Draws | Pass L | Fail: top of book | Fail: spread | Fail: variance not matched | Fail: viability |
|---|---|---|---|---|---|---|
| agent mix | 30 | 0 | 19 | 0 | 13 | 0 |
| latent | 30 | 0 | 30 | 24 | 1 | 0 |

The categories overlap, because a draw can fail more than one check.

**Agent mix.** 11 of the 30 draws have top of book inside the L band. **All 11 have a broken book in L:** one side is
empty for 25–62% of the time (median 56%), against a median of 2% for the other 19 draws. Their variance ratio is
0.03–0.90, and raising `fund_vol` lowers it further, because the book empties more often. The other 19 draws match
the variance (ratio about 1.00) but have top of book at 0.016–0.10 (median 0.05). **No draw has a healthy two-sided
book with L's top of book.**

**Latent.** Top of book is 0.017–0.31 (median 0.055), and the spread is 1.0–3.0 ticks (median 1.5).

**T regimes: the plan's own check on the first three viable draws of each family** (`calib/t_check.csv`; 48
calibration seeds, own `fund_vol`).

| Regime | Spread in bp / reference spread, 6 markets | Gate band |
|---|---|---|
| T-large (4.33 bp) | 0.48–0.73 | 0.75–1.25 |
| T-medium (0.99 bp) | 0.16–0.57 | 0.75–1.25 |
| T-small (0.30 bp) | 0.09–0.47 | 0.75–1.25 |

**Cause.** At the 10 bp reference the spread is set by the tick: about 1.05 ticks, that is 10–16 bp. With the
mechanisms held in bp, a finer tick lets the spread close to its unconstrained width. Holding the mechanisms in bp
and holding the spread in bp therefore conflict in these generators. The variance and the depth per bp behave as
intended: variance 0.70–1.15 of the reference with no rematching, depth per bp 1.0–1.3 times the reference.

## 4. Timing (seeds 90000–90002, wall time only; outputs discarded)

No market was kept, so the timing check ran on XST_a01 and XST_l01 at their own `fund_vol`, with L at the frozen
setting. The figure is seconds per job with 7 processes running in parallel, averaged over the two markets.

| | Reference | T-large | T-medium | T-small | L | T-small no gaps | L with gaps |
|---|---|---|---|---|---|---|---|
| Run A (off) | 4.2 | 5.2 | 7.6 | 9.9 | 4.2 | 9.0 | 4.0 |
| Run B (rational_strong) | 4.4 | 5.4 | 7.5 | 10.1 | 4.4 | — | — |
| Ratio to reference | 1 | 1.24 | 1.8 | 2.4 | 1.0 | | |

The plan assumed ratios of 1.5, 3, 10 and 2. If all 12 markets had been kept, Runs A and B would take about 47 CPU-hours,
roughly 6.6 h on 7 processes, against the 17 h budgeted. The calibration gate took 1 h 45 min.

## 5. Implementation choices not spelled out in the plan

1. **Variance matching can raise `fund_vol`.**
   - The lambda pilot could only lower `fund_vol` (impact added variance).
   - Here, when a regime's variance is below its reference, the bracket is extended upward: at most three expansions,
     up to 5 × the market's own `fund_vol`.
   - The secant search, the 2% tolerance, the 192 calibration seeds and the check interval are unchanged.
2. **Grid size.** The L grid and the T check used 48 calibration seeds per point; the plan named the seed range, not a
   count.
3. **Latent grid.** The latent family has no `inside_prob`, so its L grid has 9 distinct points, not 27.
4. **Statistic definitions.**
   - Spread in bp is the spread divided by the mid, averaged over the 5 s grid.
   - Top of book is the best bid size plus the best ask size, averaged over two-sided samples on the 5 s grid, divided
     by the episode's mean ten-minute volume.
5. **Timing check.** It ran on non-kept draws, because none was kept.
