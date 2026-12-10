# TAQ cross-section 2019: addendum 2 (simulated episodes with missing windows; clarifies addendum 1, section 6)

Fixed on 2026-12-10. The analysis code was validated on synthetic data and on the 24 TAQ-check stock-days. The
cross-section analysis has not been run: **no outcome statistic has been computed on any cross-section stock-day.** No
simulated persistence or response value has been looked at either.

## What was found

Addendum 1, section 6 places the decision mids of consecutive 600 s windows on one 30 s grid per simulated episode.
That needs all six windows of the episode.

- **The stored episodes keep only windows whose 20 decision mids are all finite.** This is segment_summary's rule.
  The windows carry no index, so when one is missing, the positions of the others in the hour are unknown.
- **122 of the 480 episodes miss at least one window.** All but three of them are agent-mix episodes, and the
  pattern is uneven:

  | markets | incomplete episodes |
  |---|---|
  | R2b_am_trending | 20 of 20 |
  | R2d_am_toxic | 20 of 20 |
  | XRP_pilot_a03 | 18 of 20 |
  | XLP_pilot_a04 | 14 of 20 |
  | R2a_am_anchored | 13 of 20 |
  | XRP_pilot_a01 | 12 of 20 |
  | XLP_pilot_a15 | 9 of 20 |
  | R2c_am_anchor, XLP_pilot_a09 | 5 of 20 each |
  | R1b_qr_fragile (queue-reactive), XLP_pilot_a01 | 3 of 20 each |

  No latent episode is affected.
- So addendum 1's cross-window definition, restricted to complete episodes, would drop two agent-mix markets entirely.

## Rule (fixed now)

**Primary simulated computation: pairs within windows, all 480 episodes.**

- Within each stored window, local decision k = 0, ..., 19 has mid m_k. Local slice j = 0, ..., 18 has a known sign:
  eps_j = sign(signed[j + 1]). The window's last slice has no stored flow.
- Pairs:
  - (a) enters C(l) when j + l ≤ 18;
  - (b) enters R(l) when j ≤ 18 and j + l ≤ 19.
- Lags l ∈ {1, 2, 5, 10} (30 s to 300 s). Family values and the market-then-episode bootstrap are as in addendum 1.
- These are the windows on which the committed family S4 values were computed.

**Real side, like for like (added):**

- The same within-window statistics are computed from the stocks' 30 s bins.
- Windows are 600 s blocks from 09:45, 36 per day. Local slice j of window w is 30 s bin 20w + j.
- The same pair rules apply, so the real side does not use the last slice of a window either. A pair enters R(l)
  only if both mids are valid.
- Stock values, intervals and the paired day bootstrap are as in addendum 1.

**Kept as written in addendum 1:**

- the real-side 30 s statistics over all pairs within a day;
- the cross-window simulated version, computed on the 358 complete episodes. It is reported as a sensitivity, with
  the episode counts per market.

**The descriptive comparison** of addendum 1, section 6 (share of stocks below each family value) uses the
within-window pair on both sides. The 30 s figure panels show the within-window values.

Nothing else changes.
