# Small-tick pilot: calibration under addendum 2, and the main-run record

Addendum: `simrel/reports/small_tick_pilot_addendum2.md` (commit b5365df, SHA-256 04b9a7bb…).
Calibration script: `simrel/experiments/small_tick_pilot_calib_a2.py`. Tables: `results/simrel/small_tick_pilot/calib_a2/`.
Written 16 December 2026, 23:20, **before any evaluation seed was run.**

## Agent-mix calibration on the T regimes

- Draws XST_a01 to XST_a13 were examined in draw order, and drawing stopped at 6 kept.
- **Kept:** XST_a06, a08, a09, a10, a12, a13.
- **Failures:** 7 draws, all on the variance check, each at its first failing regime: 4 in T-large, 2 in T-medium,
  1 in T-small. Every interval was wide because these markets have heavy-tailed 600 s moves.
- Latent keeps XST_l01 to l06 (addendum 1). So n = 12, and R2(b) needs ⌈0.6 × 12⌉ = 8 markets.

Kept markets, as ranges over the six markets of each family:

| | Variance ratio | Spread (bp) | Top of book / ten-minute volume |
|---|---|---|---|
| Agent mix, T-large | 0.94–1.00 | 4.6–7.8 | 0.013–0.058 |
| Agent mix, T-medium | 0.94–1.04 | 1.3–4.7 | 0.005–0.017 |
| Agent mix, T-small | 0.97–1.03 | 0.6–3.6 | 0.004–0.011 |
| Latent, T-large | 0.98–1.04 | 4.8–7.0 | 0.036–0.143 |
| Latent, T-medium | 0.98–1.06 | 2.4–4.9 | 0.014–0.038 |
| Latent, T-small | 0.98–1.06 | 2.0–4.5 | 0.010–0.024 |

The spread in bp at the reference is 10–16.

**Correction to addendum 2 section 4.** In agent mix, T-small's top of book is 0.004–0.011 of ten-minute volume, at or
below the liquid stocks' 0.0121. The statement that top of book "stays deeper than liquid stocks'" holds only for latent,
and only in most of its markets. The step 4 report shows predator results separately for the T-small markets whose top
of book is at or below 0.0121 (descriptive), as decided on 16 December before the runs.

## T-small no-gap variant: interpretation of ambiguous wording

Addendum 2 says the variant is "gated on the variance ratio only, and descriptive". On 16 December, before any strategy
or predator result existed, the team decided how to apply this:
- Failing the no-gap variance check does **not** exclude a market from the kept set.
- Market selection uses only viability and variance in T-large, T-medium and T-small at native placement. That is how
  the gate ran; no market was excluded on the no-gap check.
- A market whose no-gap check fails still has its no-gap cells run, at the closest `fund_vol` the search found. That
  result is flagged uncalibrated and left out of the gap-sensitivity summary.

**No-gap check results:**
- **Latent: all six pass.** Ratios are 0.99–1.06. Depth per bp is 1.1–1.2 times native.
- **Agent mix: all six fail.** Ratios are 0.05–0.82, even at the 2× `fund_vol` cap. With contiguous placement the price
  moves much less. At 2× `fund_vol` their ten-minute volume is 1.4–2.6 times native.
- **So the gap-sensitivity summary covers latent only.**

## Main runs

**Cells.** A cell is market × regime × arm × size, with 100 seeds (0–99).
- Run A: 12 markets × 5 configurations (reference, T-large, T-medium, T-small, T-small no gaps) × 2 sizes = 120 cells.
- Run B: 12 markets × 4 regimes × 3 arms × 2 sizes = 288 cells.
- Total: 408 cells, 40,800 jobs. One job is one seed and one size, with the twin and all 13 strategies.

**Process.**
- Launched 16 December 2026 at about 23:25, in tmux session `smalltick`, under `caffeinate -dimsu`, with the watchdog
  `simrel/experiments/small_tick_pilot_watchdog.sh` and 7 processes.
- Each finished cell is written to `results/simrel/small_tick_pilot/raw/runs/` (git-ignored).
- Progress, with wall time only, goes to `results/simrel/small_tick_pilot/runs_progress.csv`. The log is
  `results/simrel/small_tick_pilot/runs.log`.

**Projection** from the measured timings: about 125,000 CPU-seconds, so about 5 h on 7 processes. Calibration so far took
about 4 h 20 min, for a total of about 9.5 h, inside the 24 h budget. No fallback is needed.

## Changes in the job code (before launch)

- `truth_job` takes an optional list of sizes, so one job is one seed and one size.
- The tick is computed once per job, and each row records the regime's reference volume.
- Costs and predator accounts are unchanged. Predator P&L is converted to bp of order value in step 4 with round 2's
  formula, pnl_ticks / (qty × arrival_mid) × 10⁴, which does not depend on the tick.
