# Lambda pilot: does permanent impact change the decisions in the agent-mix markets? (development only)

13 November 2026. Development pilot on markets XLP_pilot_* (parameter stream default_rng(20261130), used once). No
candidate simulator was fitted, no trust rule was applied, no held-out market was drawn. The design, the levels, the
market list and the stopping rule were committed and pushed before the main run
(simrel/reports/lambda_pilot_rule.md, sha256 53c6c32c...c2fd).

## Verdict

**The rule fails at both judged levels. The family stops. Impact persistence does not change the decisions in these
markets.**

| judged level | (a) cells where keeping the lambda 0 best costs at least 0.5 bp more (need 6 of 12) | (b) rise of cross-fitted always-TWAP regret (need 1.0 bp) | result |
|---|---|---|---|
| band_low, lambda 0.6 | 0 of 12 | +0.36 bp (1.63 to 2.00; s.e. over markets 0.18; 5 of 6 markets rise) | fails |
| max_feasible, lambda 1.0 | 0 of 12 | +0.85 bp (1.63 to 2.48; s.e. over markets 0.60; 5 of 6 markets rise) | fails |

No market was excluded (the exclusion was fixed before the run; largest drift-adjusted standard error 0.85 bp).

Not judged: all-flow 0.25 has 1 of 12 cells and a rise of +0.01 bp; the trader-only comparison at 0.6 has 0 of 12
cells and a change of -0.45 bp.

What should be said next to the verdict:

- Criterion (b) at lambda 1.0 is 0.15 bp below the threshold, with a standard error of 0.60 bp across six markets.
  More than half of the rise comes from one market (a04, 4.3 to 7.8 bp). The rule uses the point estimate and it is
  below 1.0; the data do not exclude a true rise of 1 bp at this level.
- Criterion (a) is not close. In all 24 judged cells the cross-fitted cost of keeping the lambda = 0 best strategy
  is at most +0.42 bp, and in 23 of 24 it is zero or negative.
- The finding holds for the markets this family covers: calm agent-mix markets whose volatility can be matched
  (6 of 15 draws). It says nothing about collapse-prone markets, and nothing about persistence above about 0.80.

## 1. What was built

- simrel/reference_worlds/lambda_world.py: LambdaWorld, a subclass of AgentMix. Every executed market order moves
  the fundamental F by lambda times its signed size. The hook is AgentMix._note_trade, which is reached once by every
  background market order that fills and once by every injected order. No random draw is added or changed. With
  lambda = 0 the world is AgentMix bit for bit. A second mode ("trader") moves F only for injected orders; it is a
  comparison arm that uses identity.
- Units: lambda is the permanent move in bp caused by trading 1% of the market's 10-minute reference volume.
- simrel/tests/test_lambda.py, 15 tests: bit-identity at lambda = 0 (twin and the 12 strategies, event log and
  state); F moves exactly once per fill on every market-order path (manual loop and through the engine, counted
  independently at the book); trader-only passive runs are bit-identical to lambda = 0; determinism; units; the draw
  stream; the matching search on a known function and its reproducibility. All 68 tests of the repository pass.
- simrel/experiments/lambda_pilot.py (jobs), lambda_pilot_calib.py (calibration), lambda_pilot_run.py (main run),
  lambda_pilot_report.py (tables, figure, verdict).

eventsim.py, core.py, lob.py, candidate_set and the existing worlds were not changed.

## 2. Step 0 findings

- results/simrel/goal2/addendum10/rules10_frozen.json is not on this branch (it forked before the freeze). It exists
  on origin/simulator-decision-study. It was not needed; no trust rule is applied here.
- There is no real-data measurement of TWAP impact persistence in the Goal 1 outputs. The LOB-Impact relaxation
  measure and the addendum 5 recovery measure both need an intervention and exist only for simulators. The synthetic
  metaorders of slice 17 measure impact up to the last child and nothing after. The passive response ratio
  R(100)/R(1) exists for the three stocks (2.14, 1.74, 1.91) but is not TWAP persistence, and the agent-mix markets
  already exceed it without any permanent impact.
- By team decision the reference is a literature band, 2/3 to 0.87. The lower end has empirical and theoretical
  support at the end of the trading day (Farmer, Gerig, Lillo and Waelbroeck 2013; Bershova and Rakhlin 2013; Bucci,
  Benzaquen, Lillo and Bouchaud 2019, who also find further decay over later days). The upper end is a model value
  (the Obizhaeva-Wang kernel at the LOB-Impact schedule; Nigmatulin et al. 2026), not a measurement, and we could not
  retrieve that paper to confirm it. No source gives a value for 120 s after a 10-minute order. Details and wording
  are in the rule file, section 4.

## 3. Volatility matching and market selection

All-flow lambda adds variance to F and destabilises these markets. Unmatched, the 600 s variance rises by a factor of
1.2 to 3 at lambda 0.25 to 1.0 in calm markets, and at lambda 2 and above the markets run away. Each market's
fund_vol is therefore lowered until the variance of 600 s mid returns in passive episodes equals that of lambda = 0.
Windows that move more than 300 bp are left out of that variance and counted separately.

Final procedure: 192 calibration seeds, 2% tolerance, then a check on 48 seeds the search never used. A market is
matched at a level if the 95% interval of its check-seed variance ratio lies within [0.80, 1.25], and kept if it is
matched at lambda 0.25, 0.6 and 1.0. The criterion changed twice during calibration; the history and the reason are
in the rule file, section 5. The last change was made after matching results and before any cost result.

**Acceptance: 6 of 15 agent-mix draws (40%).** All 15 are viable. Dropped: five collapse-prone draws (a02, a05, a08,
a12, a13; 1% to 12% of their windows are wild at lambda = 0), and four draws whose flow-driven variance is too large
relative to their fund_vol (a03, a07, a10, a14; a14 is infeasible at 1.0 even with fund_vol at zero). Lambda 1.5 was
dropped as a level because three of the first six draws were infeasible there.

| market | fund_vol at lambda 0 | at 0.25 | at 0.6 | at 1.0 | check ratio at 0.25 | at 0.6 | at 1.0 |
|---|---|---|---|---|---|---|---|
| a01 | 0.211 | 0.195 | 0.169 | 0.136 | 1.01 [0.98, 1.03] | 1.01 [0.97, 1.07] | 0.98 [0.94, 1.03] |
| a04 | 0.252 | 0.225 | 0.186 | 0.129 | 1.00 [0.91, 1.10] | 1.04 [0.95, 1.15] | 0.95 [0.86, 1.07] |
| a06 | 0.199 | 0.174 | 0.135 | 0.080 | 1.02 [0.98, 1.05] | 0.97 [0.92, 1.02] | 0.97 [0.87, 1.09] |
| a09 | 0.158 | 0.140 | 0.114 | 0.080 | 1.00 [0.96, 1.04] | 0.97 [0.90, 1.03] | 0.88 [0.81, 0.97] |
| a11 | 0.120 | 0.106 | 0.075 | 0.035 | 1.06 [1.04, 1.10] | 0.97 [0.92, 1.02] | 0.95 [0.86, 1.06] |
| a15 | 0.195 | 0.176 | 0.145 | 0.096 | 1.05 [0.99, 1.10] | 1.08 [1.00, 1.21] | 1.00 [0.91, 1.09] |

At lambda 1.0 the exogenous fund_vol is cut by 35% to 70%, so most of the price variance then comes from order
flow. Residual changes in the kept markets (calibration episodes): volume -7% at 1.0, 60 s return autocorrelation
0.05 to 0.09, trade-sign autocorrelation 0.24 to 0.22; spread, depth and 5 s volatility unchanged. The table of all
15 draws is in the rule file; results/simrel/goal2/lambda_pilot/calib_final.csv has every number.

## 4. Persistence calibration

Measure: 120 s retention, the mean displacement of the mid against the unperturbed twin 120 s after the deadline
over the mean displacement at the deadline, for TWAP at the 15% size.

| | lambda 0 | 0.25 | 0.6 | 1.0 | trader-only 0.6 |
|---|---|---|---|---|---|
| calibration seeds, 300 per market, pooled | -0.01 [-0.43, 0.31] | 0.39 [0.16, 0.59] | 0.76 [0.64, 0.89] | 0.79 [0.70, 0.89] | not run |
| evaluation seeds (E4), 100 per market, pooled | 0.34 [-0.51, 0.71] | 0.37 [0.05, 0.69] | 0.77 [0.54, 1.09] | 0.83 [0.65, 1.01] | 0.82 [0.66, 1.00] |
| displacement at the deadline / 120 s later, bp (evaluation) | 5.2 / 1.8 | 5.0 / 1.9 | 6.7 / 5.2 | 13.2 / 10.9 | 11.8 / 9.7 |

- The two judged levels reach the lower part of the literature band (2/3 to 0.87). The upper part, above about
  0.80, is unreachable under volatility matching in these markets. Since the 120 s retention should be at least the
  long-horizon ratio, these markets sit at the low-persistence end.
- band_low was set at 0.6 from the first-pass curve (2/3 predicted). On the final six markets it gives 0.76 to
  0.77. By decision the level was not re-picked.
- The two judged levels differ little in the ratio and clearly in the amount that stays: 5 bp against 11 bp.
- About 2 to 3 bp of the deadline displacement recovers at every lambda; the part that stays grows with lambda.
- Single markets are noisy (retention per market at 0.6 ranges from 0.41 to 1.34 on evaluation seeds). At the 5%
  size the displacements are 1 to 4 bp and the ratio is not usable.
- The trader-only arm at 0.6 leaves about twice the displacement of all-flow 0.6 (9.7 against 5.2 bp). In the
  all-flow market the background flow that trades against the order moves F back.

## 5. E1: costs

Mean over the six agent-mix markets, 100 seeds per market, bp. Costs are implementation shortfall.

| arm | size | TWAP cost | TWAP regret | cross-fitted | signal reversal minus TWAP | signal reversal minus best |
|---|---|---|---|---|---|---|
| lambda 0 | 5% | 8.91 | 2.68 | 1.45 | -2.68 | 0.00 |
| lambda 0 | 15% | 11.47 | 2.24 | 1.82 | -1.86 | 0.38 |
| all-flow 0.25 | 5% | 9.26 | 3.38 | 0.96 | -2.68 | 0.70 |
| all-flow 0.25 | 15% | 11.41 | 2.64 | 2.33 | -2.64 | 0.00 |
| all-flow 0.6 | 5% | 9.64 | 2.94 | 1.47 | -2.86 | 0.08 |
| all-flow 0.6 | 15% | 13.44 | 2.52 | 2.52 | -2.52 | 0.00 |
| all-flow 1.0 | 5% | 9.84 | 4.05 | 1.95 | -3.83 | 0.22 |
| all-flow 1.0 | 15% | 15.84 | 3.13 | 3.02 | -2.89 | 0.25 |
| trader-only 0.6 | 5% | 10.10 | 2.74 | 0.84 | -2.74 | 0.00 |
| trader-only 0.6 | 15% | 14.75 | 1.82 | 1.51 | -1.81 | 0.02 |

**The best strategy does not move away from signal reversal.**

| arm | cells (of 12) where P6_signal_reversal is the true best | other best strategies | label differs from lambda 0 |
|---|---|---|---|
| lambda 0 | 11 | P2_front_b2 (a11, 15%) | |
| all-flow 0.25 | 11 | P2_front_b4 (a01, 5%) | 2 |
| all-flow 0.6 | 11 | P2_front_b4 (a11, 5%) | 2 |
| all-flow 1.0 | 10 | P1_immediate (a09, 5%), P2_front_b4 (a11, 15%) | 2 |
| trader-only 0.6 | 11 | P2_front_b2 (a11, 15%) | 0 |

- The few label changes are noise: at the judged levels the lambda = 0 best is within 0.4 to 1.3 bp of the new best
  with a standard error of 0.5 to 3 bp, and cross-fitted the difference is zero or negative except one cell at
  +0.42 bp.
  Resampling the 100 seeds changes the best strategy of a cell in 13% to 23% of resamples in every arm, including
  lambda = 0.
- Signal reversal's lead over TWAP grows with lambda (5%: 2.7 to 3.8 bp; 15%: 1.9 to 2.9 bp).
- Permanent impact raises the cost of every schedule by a similar amount. TWAP at 15% costs 11.5, 13.4 and 15.8 bp
  at lambda 0, 0.6 and 1.0. The cost of each strategy relative to TWAP barely moves:

| strategy, cost minus TWAP (bp) | 5%: lambda 0 | 0.6 | 1.0 | 15%: lambda 0 | 0.6 | 1.0 |
|---|---|---|---|---|---|---|
| P1_immediate | 1.27 | 0.51 | 0.13 | 9.87 | 9.05 | 6.88 |
| P2_front_b2 | -0.39 | -0.72 | -0.42 | -0.05 | 0.08 | 0.08 |
| P2_front_b4 | -0.48 | -0.90 | -0.62 | 1.28 | 1.37 | 1.01 |
| P3_back_b-2 | 1.22 | 1.13 | 0.71 | 1.74 | 1.98 | 0.62 |
| P4_pov_1x | 2.13 | 2.19 | 2.18 | 4.28 | 5.52 | 4.53 |
| P4_pov_2x | 2.35 | 2.51 | 2.00 | 7.46 | 6.98 | 6.46 |
| P5_liquidity | 2.53 | 2.77 | 2.91 | 1.34 | 2.28 | 1.97 |
| P6_signal_momentum | 3.59 | 4.17 | 3.93 | 2.62 | 3.81 | 3.30 |
| P6_signal_reversal | -2.68 | -2.86 | -3.83 | -1.86 | -2.52 | -2.89 |
| P7_risk_0.5 | 2.40 | 1.24 | 1.78 | 5.22 | 5.88 | 6.12 |
| P7_risk_2 | 4.69 | 3.01 | 3.50 | 10.77 | 10.47 | 10.63 |

  The one visible trend is that selling at once becomes relatively cheaper as
  lambda rises (at 15%: 9.9 to 6.9 bp above TWAP), as expected when impact no longer fades; it stays far from best.

Cross-fitted always-TWAP regret per market, mean of the two sizes (bp):

| market | lambda 0 | 0.25 | 0.6 | 1.0 | trader-only 0.6 |
|---|---|---|---|---|---|
| a01 | 1.08 | 2.47 | 1.68 | 1.38 | 0.30 |
| a04 | 4.32 | 2.21 | 5.09 | 7.78 | 1.68 |
| a06 | 2.81 | 3.43 | 3.22 | 1.81 | 3.04 |
| a09 | 0.57 | 0.24 | 0.71 | 1.16 | 0.13 |
| a11 | 0.00 | 1.08 | -0.39 | 0.61 | 0.40 |
| a15 | 1.01 | 0.43 | 1.66 | 2.15 | 1.50 |
| mean | 1.63 | 1.64 | 2.00 | 2.48 | 1.18 |

## 6. Latent reference markets

Run at their own parameters only (the latent family already has persistent impact).

| market | size | TWAP cost | best strategy | TWAP regret | cross-fitted | second best, gap |
|---|---|---|---|---|---|---|
| l01 | 5% | 5.11 | P6_signal_reversal | 3.13 (s.e. 0.60) | 3.13 | P4_pov_1x, 2.91 |
| l01 | 15% | 6.28 | P6_signal_reversal | 1.97 (0.36) | 1.97 | P3_back_b-2, 1.93 |
| l02 | 5% | 1.95 | P6_signal_reversal | 1.83 (1.55) | 1.24 | P4_pov_1x, 0.04 |
| l02 | 15% | 2.49 | P6_signal_reversal | 1.46 (1.01) | 0.69 | P5_liquidity, 0.25 |

- Signal reversal is the best strategy in all four latent cells too, clearly in l01 and by a margin within noise
  in l02.
- 120 s retention at 15%: l01 1.08 [0.93, 1.27] on a deadline displacement of 2.7 bp, so its impact is fully
  persistent at this horizon. In l02 the displacement is 0.1 bp and the ratio cannot be measured.
- So a family with persistent impact by construction also has signal reversal as its best strategy. This agrees
  with the lambda result: the advantage of signal reversal in these markets does not come from impact fading.

## 7. E2: observability

Addendum 10 diagnostic features on three-hour passive samples, 20 per market and arm, against 20 lambda = 0 samples
on other seeds. Pooled cross-validated AUC, with the 95th percentile of 200 label permutations.

| arm | pooled AUC | permutation 95th percentile | p |
|---|---|---|---|
| lambda 0 against lambda 0 (null) | 0.47 | 0.57 | 0.72 |
| all-flow 0.25 | 0.47 | 0.57 | 0.69 |
| all-flow 0.6 | 0.59 | 0.57 | 0.035 |
| all-flow 1.0 | 0.67 | 0.59 | 0.005 |
| trader-only 0.6 (comparison) | 0.48 | 0.58 | 0.67 |

- All-flow lambda is visible in passive data at 0.6 and 1.0, weakly, and not at 0.25. Per market at 1.0 the AUC
  ranges from 0.54 to 0.80.
- The trader-only arm is invisible by construction: all 120 of its samples are bit-identical to the lambda = 0
  samples of the same seeds. Its AUC equals the null up to the assignment of folds.
- What moves (in standard deviations of the lambda = 0 samples, pooled; sign agrees in the number of markets given):
  the trade-sign memory exponent gamma_flow falls (-1.2 at 0.6 and -2.0 at 1.0; 6 of 6 markets); the link between
  depth imbalance and past signed flow rises at 1.0 (+0.5; 5 of 6); the 30 s variance ratio falls at 1.0 (-0.3; 5 of
  6). The Hurst exponent, the 25-trade block autocorrelation and the longer variance ratios do not move.
- The visibility is partly a side effect of the matching: lowering fund_vol changes how much of the flow comes from
  fundamentalists, which changes trade-sign memory. The features do not isolate persistence itself.

## 8. E3: viability

All 32 market and arm cells pass the viability rule (no failed runs; share of twins moving more than 300 bp at most
0.025, in a11 at lambda 1.0, zero elsewhere). Agent-mix means over 40 twins: volume 62,700 at lambda 0 and 59,500 at
1.0; spread 10.8 bp in every arm; 10-minute absolute move 41 bp in every arm.

## 9. Limits

- **Scope.** Six calm markets out of 15 draws. Collapse-prone markets and markets with low fund_vol are outside the
  family. The result may not hold there.
- **Persistence range.** Retention reaches about 0.8, not the 0.87 end of the band, and the band itself is weakly
  sourced for this horizon. Nothing here tests strong persistence.
- **Power of (b).** The rise at lambda 1.0 is 0.85 bp with a standard error of 0.60 bp over six markets. The pilot
  cannot tell 0.85 from 1.0. It can say that the best strategy does not change, which is the stronger part of the
  finding.
- **Matching changes the market.** At lambda 1.0 the exogenous volatility is cut by 35% to 70%. The matched market
  has the same 600 s variance but a different source of it, slightly lower volume and more 60 s momentum. The
  comparison is "same volatility, impact persistent" and not "same market plus persistence".
- **One mechanism.** Permanent impact is linear in signed volume and the same for every trader. A concave or
  decaying-then-permanent rule was not tried.
- **Variance definition.** The matched variance leaves out windows that move more than 300 bp. In the kept markets
  such windows are 0.0% to 0.2% of the total.
- **Criterion changes.** The matching criterion and the exclusion were both changed after calibration results had
  been seen and before any cost result existed. Both changes and their reasons are recorded in the rule file.
- **Strategy count.** The task text said 13 strategies; candidate_set holds 12 and those were used.
- **Twins in E3.** The reference volume (lambda = 0 twins) is used to size orders in every arm, so at lambda 1.0 the
  15% order is about 16% of that arm's own volume.

## 10. Files

- Rule: simrel/reports/lambda_pilot_rule.md
- Results: results/simrel/goal2/lambda_pilot/ (verdict.csv, verdict_cells.csv, e1_summary.csv, e1_costs.csv,
  e1_best_strategy_noise.csv, e2_auc.csv, e2_feature_differences.csv, e2_identity.csv, e3_viability.csv,
  e4_persistence.csv, calib_*.csv, arms.json, pilot_markets.json, fig_lambda_pilot.png, log_run.txt). Raw pickles
  are not committed.
- No draft design was written, because the rule failed.
