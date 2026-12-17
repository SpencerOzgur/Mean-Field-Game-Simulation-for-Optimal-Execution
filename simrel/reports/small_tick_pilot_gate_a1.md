# Small-tick pilot: calibration gate under addendum 1

Addendum: `simrel/reports/small_tick_pilot_addendum1.md` (commit 512c9b0, SHA-256 1c29bd4b…). Run 16 December 2026.
Script: `simrel/experiments/small_tick_pilot_calib_a1.py`. Tables: `results/simrel/small_tick_pilot/calib_a1/`.
**No evaluation seed was run, and no strategy cost or predator P&L was computed.** No threshold was changed.

**Outcome: agent mix keeps 0 markets, latent keeps 6 (under L3, case 1). Agent mix has fewer than 4, so under addendum 1
section 4 the pilot stops.**

## Code and regression test

- Code changes, both off by default:
  - `limit_size_mult` may be below 1 (sizes rounded to whole shares);
  - new `market_mult`, which scales noise market orders only, together with their intensity cap;
  - per-side empty-book shares are recorded.
- The bit-for-bit regression test was run again after these changes: 680 rows, 28,320 fields, 0 differences. 77 of 77
  repository tests pass.

## L grid (extended; 48 calibration seeds per point; own `fund_vol`)

**Agent mix** (XST_a01, a02, a03; 135 points): **no eligible point.**
- XST_a02 has one side of its L book empty at least 11.5% of the time at every grid point (25–51% typical).
- Every point therefore fails the requirement that all three grid markets be two-sided.
- Apart from that market:
  - XST_a01 is two-sided at 114 points, and has top of book in the band at one of them (0.0114).
  - XST_a03 is two-sided at 77 points, with top of book no lower than 0.0197.
- With no frozen setting, L cannot be run for agent mix, and no agent-mix market can be kept.

**Latent** (XST_l01, l02, l03; 45 points):
- 34 points are eligible. The frozen setting is `level_p` 0.35, sizes × 0.5, noise market orders × 2.
- **No point has top of book in the band with a two-sided book in any of the three markets.** The lowest two-sided
  values are 0.016–0.021.
- So L3 case 1 applies: latent markets are judged on the T regimes only.

## Gate

- **Agent mix:** not run, because there is no L setting.
- **Latent:** XST_l01 to XST_l06, the first six draws, pass viability and variance in T-large, T-medium and T-small.
  - Variance ratios are 0.98–1.06. Every 95% interval lies inside [0.80, 1.25].
  - `fund_vol` ends at 0.94–1.03 × its own value.
  - No twin failed and no twin had a wild move.

**Reported, not gated:** spread, top of book, sidedness and depth for these six markets, as ranges.

| | T-large | T-medium | T-small |
|---|---|---|---|
| spread (bp); reference 10.1–11.3 | 4.8–7.0 | 2.4–4.9 | 2.0–4.5 |
| spread (ticks) | 1.1–1.6 | 2.4–4.9 | 6.5–15.1 |
| top of book / ten-minute volume | 0.036–0.143 | 0.014–0.038 | 0.010–0.024 |
| one side empty | 0 | 0 | 0 |
| depth per bp (reference 93–156) | 98–159 | 112–176 | 125–198 |

## Timing

Wall time only, seeds 90000–90002, on XST_l01. The figure is seconds per job, with 7 processes in parallel.

| | Reference | T-large | T-medium | T-small | T-small no gaps |
|---|---|---|---|---|---|
| Run A (off) | 3.4 | 3.8 | 5.9 | 8.2 | 6.7 |
| Run B (rational_strong) | 3.4 | 3.9 | 6.0 | 7.7 | — |

Agent-mix times measured in step 2 were 4.2, 5.2, 7.6 and 9.9 s, and 4.2 s in L. The addendum 1 calibration took
60 min, so step 2 and addendum 1 together used 2 h 50 min of the 24 h budget.
