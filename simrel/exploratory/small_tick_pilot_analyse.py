"""
Small-tick pilot, step 4: rules, tables, figure and LaTeX rows (plan simrel/reports/small_tick_pilot_plan.md, 299514a;
addendum 1, 512c9b0; addendum 2, b5365df; run record adbf469).

    python simrel/exploratory/small_tick_pilot_analyse.py s3s4 [procs]   passive check episodes for S3/S4 (cached)
    python simrel/exploratory/small_tick_pilot_analyse.py report         everything else, from the cached files

Inputs (read only):
    raw/runs/*.pkl                      Runs A and B (408 cells, 100 seeds each)
    calib_a2/run_config.json            markets, regimes, fund_vol, reference volumes
    calib_a1/gate_log.csv, calib_a2/gate_log.csv, calib_a2/variants.csv
                                        calibration statistics on the check seeds (spread, top of book, depth per bp)
    results/simrel/goal2/taq_xsec_ticksplit/split_A.csv
                                        real-stock S3/S4 group medians (C-filtered, whole day)

Definitions (as in the earlier pilots' code):
    best strategy      lowest mean true cost (is_bps) over the 13 strategies of the run (reactive set: the 12 of
                       candidate_set and P0r_twap_random), as reactive_pilot_report.e2
    cross-fitted       seeds 0-49 and 50-99 each choose the best for the other half; the two out-of-half values are
                       averaged (lambda_pilot_report.e1, reactive_pilot_report.e2)
    keep cost (R1 a)   cost of keeping the same market and size's reference best (chosen on all 100 reference seeds)
                       over the regime's best, cross-fitted (lambda_pilot_report.e1, "keep_lam0_best_crossfit_bps")
    predator P&L       pred_pnl_ticks / (qty x arrival_mid) x 1e4, bp of the order's value (reactive_round2_report);
                       fee setting subtracts 0.3 bp x predator volume / qty (every predator fill, entry and exit, valued
                       at the arrival mid)
    TWAP cost change   paired by seed: TWAP's is_bps under the arm minus under off (Run A), same market, regime, size

Bootstrap (plan section 10): default_rng(20261219), 2,000 resamples. Each resample draws markets with replacement and,
within each market, seeds with replacement inside each cross-fit half (0-49, 50-99), so the half structure of the
cross-fit is kept; the same seed draw is used for every regime, arm and strategy of a market (paired). Per-market
intervals use the seed draws only. Subgroup intervals draw their markets within the subgroup from the same stream.

For statistics that choose a best strategy (cross-fitted regret, keep cost), resampling seeds adds noise to the choice
and shifts the bootstrap distribution downward, so the plan's interval can sit off-centre (once, it excludes the point
estimate). Next to those, a market-only interval (seeds fixed, the same market draws) is reported as a descriptive
sensitivity. The rules use point estimates, so neither interval decides anything.
"""

from __future__ import annotations

import glob
import json
import math
import pickle
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from simrel.experiments import small_tick_pilot as S  # noqa: E402

OUT = S.OUT
RAW = S.RAW
AN = OUT / "analysis"
CFG = json.loads((OUT / "calib_a2" / "run_config.json").read_text())
MARKETS = CFG["markets"]
AM = CFG["agent_mix_kept"]
LAT = CFG["latent_kept"]
REG = ["ref", "T_large", "T_medium", "T_small"]
REG_A = REG + ["T_small_nogap"]
T_REG = ["T_large", "T_medium", "T_small"]
ARMS = ["off", "aggressive_strong", "rational_medium", "rational_strong"]
RATIONAL = ["rational_medium", "rational_strong"]
SIZES = [0.05, 0.15]
TWAP, P0R = "P0_twap", "P0r_twap_random"
N_SEED, HALF = 100, 50
N_BOOT, BOOT_SEED = 2000, 20261219
FEE_BP = 0.3
KEEP_BP, BEST_SHARE, REGRET_RISE_BP = 0.5, 0.5, 1.0  # R1 (a), (a) share of cells, (b)
R2_RISE_BP = 1.0
N_R2 = math.ceil(0.6 * len(MARKETS))
LIQUID = {"spread_bps": 1.9, "tob_over_v10": 0.0121}  # INTC/CSCO median (plan section 2 targets)
TICK = {"ref": 10.0, "T_large": 4.33, "T_medium": 0.99, "T_small": 0.30}
LAB = {"ref": "10 bp (ref)", "T_large": "T-large 4.33 bp", "T_medium": "T-medium 0.99 bp", "T_small": "T-small 0.30 bp",
       "T_small_nogap": "T-small, no gaps"}
SPLIT_GROUP = {"T_large": "large", "T_medium": "medium", "T_small": "small"}
S3S4_DIR = RAW / "s3s4"


def fam(m: str) -> str:
    return "agent-mix" if m in AM else "latent"


# ===================================================================== S3 / S4 (passive check episodes)
def s3s4_job(args) -> dict:
    """One passive episode on a check seed, recorded as reversal_check.passive_job does (bid, ask on the 5 s grid after
    a 600 s warm-up, and the trade tape), then reduced with simrel.metrics.reversal.segment_summary. Same world, seed and
    grid as the calibration check episode of that market and regime."""
    from simrel.eventsim import GRID_DT
    from simrel.lob import Book
    from simrel.metrics import reversal as RV

    market, regime, kw, fund_vol, seed = args
    warnings.filterwarnings("ignore")
    model = S.base_world(market, kw, seed, fund_vol)
    book, tape, t = Book(), [], 0.0
    model.init_book(book)
    bid, ask = [], []
    end = S.WARMUP_S + S.EPISODE_S
    while t < end + 1e-9:
        if t >= S.WARMUP_S - 1e-9:
            bb, ba = book.best_bid(), book.best_ask()
            bid.append(float(bb) if bb is not None else np.nan)
            ask.append(float(ba) if ba is not None else np.nan)
        if t >= end - 1e-9:
            break
        model.advance(book, t, t + GRID_DT, tape)
        t += GRID_DT
    tr = np.array([(x[0] - S.WARMUP_S, x[1]) for x in tape if x[0] >= S.WARMUP_S], dtype=float).reshape(-1, 2)
    s = RV.segment_summary(np.array(bid), np.array(ask), tr, 1.0)
    s.update({"market": market, "regime": regime, "seed": seed})
    return s


def run_s3s4(procs: int) -> None:
    S3S4_DIR.mkdir(parents=True, exist_ok=True)
    todo = [(m, r) for m in MARKETS for r in REG if not (S3S4_DIR / f"{m}_{r}.pkl").exists()]
    jobs = [(m, r, CFG["configs"][m][r]["kw"], CFG["configs"][m][r]["fund_vol"], S.SEED_CHECK + i) for m, r in todo for i in range(S.N_CHECK)]
    print(f"{len(todo)} market-regime pairs, {len(jobs)} episodes", flush=True)
    buf, t0 = {}, time.time()
    with Pool(procs) as pool:
        for k, seg in enumerate(pool.imap_unordered(s3s4_job, jobs, chunksize=1), 1):
            key = (seg["market"], seg["regime"])
            buf.setdefault(key, []).append(seg)
            if len(buf[key]) == S.N_CHECK:
                p = S3S4_DIR / f"{key[0]}_{key[1]}.pkl"
                pickle.dump(sorted(buf.pop(key), key=lambda x: x["seed"]), open(p.with_suffix(".tmp"), "wb"))
                p.with_suffix(".tmp").replace(p)
            if k % 100 == 0:
                print(f"  {k}/{len(jobs)} episodes, {(time.time() - t0) / 60:.1f} min", flush=True)
    print("done", flush=True)


def s3s4_table() -> pd.DataFrame:
    from simrel.metrics import reversal as RV

    split = pd.read_csv(ROOT / "results" / "simrel" / "goal2" / "taq_xsec_ticksplit" / "split_A.csv")
    split = split[(split["variant"] == "C-filtered") & (split["period"] == "day")].set_index("group")
    rows = []
    for m in MARKETS:
        for r in REG:
            segs = pickle.load(open(S3S4_DIR / f"{m}_{r}.pkl", "rb"))
            qty = RV.parent_qty(segs)
            g = np.concatenate([RV.window_gaps(s, qty)["s4"] for s in segs])
            b, tstat = RV.s3(segs)
            ctx = RV.context(segs)
            row = {"market": m, "family": fam(m), "regime": r, "episodes": len(segs), "S3_bp": b, "S3_t": tstat, "S4_bp": float(g.mean()),
                   "S4_se": float(g.std(ddof=1) / np.sqrt(len(g))), "n_windows": len(g), "parent_qty": qty,
                   "tick_bp": ctx["tick_bp"], "spread_ticks": ctx["spread_ticks"], "spread_bp": ctx["spread_bp"]}
            if r in SPLIT_GROUP:
                sg = split.loc[SPLIT_GROUP[r]]
                row.update({"real_group": SPLIT_GROUP[r], "real_n": int(sg["n"]), "real_med_S3_bp": sg["med_S3_bp"], "real_med_S3_bp_lo": sg["med_S3_bp_lo"],
                            "real_med_S3_bp_hi": sg["med_S3_bp_hi"], "real_med_S4_bp": sg["med_S4_bp"], "real_med_S4_bp_lo": sg["med_S4_bp_lo"],
                            "real_med_S4_bp_hi": sg["med_S4_bp_hi"], "real_med_half_spread_bp": sg["med_hs_bp"]})
            rows.append(row)
    return pd.DataFrame(rows)


# ===================================================================== data
def load_runs() -> pd.DataFrame:
    cache = RAW / "analysis_frame.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    rows = []
    for f in sorted(glob.glob(str(RAW / "runs" / "*.pkl"))):
        rows += pickle.load(open(f, "rb"))
    df = pd.DataFrame(rows)
    df = df[df["policy"] != "none"].copy()
    keep = ["market", "regime", "arm", "size_frac", "seed", "policy", "is_bps", "unfilled_frac", "qty", "arrival_mid", "tick_bp",
            "pred_pnl_ticks", "pred_volume", "trig_task", "twin_spread_bps", "spread_bps"]
    df = df[keep]
    df.to_pickle(cache)
    return df


def calib_stats() -> pd.DataFrame:
    """Check-seed calibration statistics per market and regime (native placement), and the reference values."""
    a1 = pd.read_csv(OUT / "calib_a1" / "gate_log.csv")
    a2 = pd.read_csv(OUT / "calib_a2" / "gate_log.csv")
    g = pd.concat([a1[a1["market"].isin(LAT)], a2[a2["market"].isin(AM)]])
    g = g[g["regime"].isin(T_REG) & (g["setting"] == "native")].drop_duplicates(["market", "regime"], keep="last")
    cols = ["market", "regime", "spread_bps", "spread_ticks", "tob_over_v10", "depth_per_bp", "gap_rate", "ratio_check", "check_lo", "check_hi"]
    out = g[cols].copy()
    ref = g.drop_duplicates("market")[["market", "ref_spread_bps", "ref_spread_ticks", "ref_tob_over_v10", "ref_depth_per_bp"]]
    ref = ref.rename(columns=lambda c: c.replace("ref_", "")).assign(regime="ref")
    v = pd.read_csv(OUT / "calib_a2" / "variants.csv")
    v = v[v["market"].isin(MARKETS)][cols + ["passes_variance_only"]]
    out = pd.concat([out, ref, v], ignore_index=True)
    out["family"] = out["market"].map(fam)
    return out


def cube(df: pd.DataFrame, arm: str, regs: list, col: str = "is_bps", pols: list | None = None):
    """Array [market, regime, size, seed, policy] of one column for one arm."""
    d = df[(df["arm"] == arm) & df["regime"].isin(regs)]
    pols = pols or sorted(d["policy"].unique())
    p = d.pivot_table(index=["market", "regime", "size_frac", "seed"], columns="policy", values=col, aggfunc="first")
    idx = pd.MultiIndex.from_product([MARKETS, regs, SIZES, range(N_SEED)])
    p = p.reindex(idx)[pols]
    assert not p.isna().any().any(), f"missing values in {arm} {col}"
    return p.to_numpy(float).reshape(len(MARKETS), len(regs), len(SIZES), N_SEED, len(pols)), pols


# ===================================================================== bootstrap draws
def draws(groups: dict) -> list:
    """Point estimate first (identity), then N_BOOT resamples: (markets, seed index per market, {group: markets})."""
    nm = len(MARKETS)
    ident = np.tile(np.arange(N_SEED), (nm, 1))
    out = [(np.arange(nm), ident, {k: np.array(v) for k, v in groups.items()})]
    rng = np.random.default_rng(BOOT_SEED)
    for _ in range(N_BOOT):
        mk = rng.integers(0, nm, nm)
        sid = np.concatenate([rng.integers(0, HALF, (nm, HALF)), HALF + rng.integers(0, HALF, (nm, HALF))], axis=1)
        gm = {k: np.array(v)[rng.integers(0, len(v), len(v))] for k, v in groups.items()}
        out.append((mk, sid, gm))
    return out


def ci(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, float)
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def seed_take(X: np.ndarray, sid: np.ndarray) -> np.ndarray:
    """X [market, ..., seed, ...] with the seed axis at position 3 (market, regime, size, seed, ...): resample seeds."""
    return np.take_along_axis(X, sid.reshape(sid.shape[0], 1, 1, N_SEED, *([1] * (X.ndim - 4))), axis=3)


# ===================================================================== Run A: R1 and table (i)
def run_a(df: pd.DataFrame, D: list):
    A, pols = cube(df, "off", REG_A)
    it, ir = pols.index(TWAP), REG_A.index("ref")
    stats = []  # per draw: dict of arrays [market, regime, size] (markets not yet resampled)
    for _, sid, _ in D:
        X = seed_take(A, sid)
        ha, hb = X[:, :, :, :HALF].mean(3), X[:, :, :, HALF:].mean(3)
        full = 0.5 * (ha + hb)
        ba, bb = ha.argmin(-1), hb.argmin(-1)
        g = lambda H, j: np.take_along_axis(H, j[..., None], -1)[..., 0]  # noqa: E731
        xfit = 0.5 * ((hb[..., it] - g(hb, ba)) + (ha[..., it] - g(ha, bb)))
        b0 = np.broadcast_to(full[:, ir].argmin(-1)[:, None, :], ba.shape)
        keep = 0.5 * ((g(hb, b0) - g(hb, ba)) + (g(ha, b0) - g(ha, bb)))
        best = full.argmin(-1)
        stats.append({"xfit": xfit, "keep": keep, "plain": full[..., it] - full.min(-1), "best": best, "twap": full[..., it],
                      "bestcost": full.min(-1), "p0r": full[..., pols.index(P0R)] - full[..., it],
                      "p6r": full[..., pols.index("P6_signal_reversal")] - full.min(-1)})
    pt = stats[0]
    # per-cell table (point estimates; seed-only intervals for regret)
    cells = []
    for i, m in enumerate(MARKETS):
        for j, r in enumerate(REG_A):
            for k, f in enumerate(SIZES):
                xs = np.array([s["xfit"][i, j, k] for s in stats[1:]])
                cells.append({"market": m, "family": fam(m), "regime": r, "size_frac": f, "twap_cost_bps": pt["twap"][i, j, k],
                              "best_policy": pols[pt["best"][i, j, k]], "ref_best_policy": pols[pt["best"][i, ir, k]],
                              "twap_regret_bps": pt["plain"][i, j, k], "twap_regret_crossfit_bps": pt["xfit"][i, j, k],
                              "twap_regret_crossfit_seed_lo": ci(xs)[0], "twap_regret_crossfit_seed_hi": ci(xs)[1],
                              "keep_ref_best_crossfit_bps": pt["keep"][i, j, k], "cell_changed": bool(pt["keep"][i, j, k] >= KEEP_BP),
                              "reversal_minus_best_bps": pt["p6r"][i, j, k]})
    cells = pd.DataFrame(cells)
    # regime x size table and R1, with the market bootstrap
    t1, r1 = [], []
    for j, r in enumerate(REG_A):
        mk_all = [D[b][0] for b in range(len(D))]
        for k, f in enumerate(SIZES):
            vals = {key: np.array([stats[b][key][mk_all[b], j, k].mean() for b in range(len(D))]) for key in ("xfit", "plain", "keep", "p0r")}
            rise = np.array([(stats[b]["xfit"][mk_all[b], j, k] - stats[b]["xfit"][mk_all[b], ir, k]).mean() for b in range(len(D))])
            # market-only bootstrap (seeds fixed): descriptive sensitivity for the selection-based statistics
            mo_x = np.array([pt["xfit"][mk_all[b], j, k].mean() for b in range(1, len(D))])
            mo_r = np.array([(pt["xfit"][mk_all[b], j, k] - pt["xfit"][mk_all[b], ir, k]).mean() for b in range(1, len(D))])
            nchg = np.array([(stats[b]["keep"][mk_all[b], j, k] >= KEEP_BP).sum() for b in range(len(D))])
            bests = pd.Series([pols[x] for x in pt["best"][:, j, k]])
            ref_b = [pols[x] for x in pt["best"][:, ir, k]]
            t1.append({"regime": r, "size_frac": f, "markets": len(MARKETS), "twap_regret_crossfit_bps": vals["xfit"][0], "lo": ci(vals["xfit"][1:])[0],
                       "hi": ci(vals["xfit"][1:])[1], "change_vs_ref_bps": rise[0], "change_lo": ci(rise[1:])[0], "change_hi": ci(rise[1:])[1],
                       "twap_regret_plain_bps": vals["plain"][0], "keep_ref_best_mean_bps": vals["keep"][0], "keep_lo": ci(vals["keep"][1:])[0],
                       "keep_hi": ci(vals["keep"][1:])[1], "cells_keep_ge_0_5": int(nchg[0]), "modal_best": bests.mode().iloc[0],
                       "modal_best_count": int((bests == bests.mode().iloc[0]).sum()), "best_differs_from_ref": int(sum(a != b for a, b in zip(bests, ref_b))),
                       "best_is_twap_or_p0r": int(bests.isin([TWAP, P0R]).sum()), "p0r_minus_twap_bps": vals["p0r"][0], "p0r_lo": ci(vals["p0r"][1:])[0],
                       "p0r_hi": ci(vals["p0r"][1:])[1], "twap_cost_change_vs_ref_bps": float((pt["twap"][:, j, k] - pt["twap"][:, ir, k]).mean()),
                       "best_cost_change_vs_ref_bps": float((pt["bestcost"][:, j, k] - pt["bestcost"][:, ir, k]).mean()),
                       "mo_lo": ci(mo_x)[0], "mo_hi": ci(mo_x)[1], "change_mo_lo": ci(mo_r)[0], "change_mo_hi": ci(mo_r)[1]})
        if r == "T_small_nogap":
            continue
        # R1 per regime: (a) cells over both sizes; (b) rise averaged over sizes within market, then over markets
        a_cnt = np.array([(stats[b]["keep"][mk_all[b], j] >= KEEP_BP).sum() for b in range(len(D))])
        a_mean = np.array([stats[b]["keep"][mk_all[b], j].mean() for b in range(len(D))])
        b_rise = np.array([(stats[b]["xfit"][mk_all[b], j] - stats[b]["xfit"][mk_all[b], ir]).mean(-1).mean() for b in range(len(D))])
        ncell = len(MARKETS) * len(SIZES)
        mo_b = np.array([(pt["xfit"][mk_all[b], j] - pt["xfit"][mk_all[b], ir]).mean(-1).mean() for b in range(1, len(D))])
        mo_a = np.array([pt["keep"][mk_all[b], j].mean() for b in range(1, len(D))])
        rise_m = (pt["xfit"][:, j] - pt["xfit"][:, ir]).mean(-1)
        r1.append({"regime": r, "judged": r in T_REG, "cells": ncell, "a_cells_keep_ge_0_5": int(a_cnt[0]), "a_needed": math.ceil(BEST_SHARE * ncell),
                   "a_cells_lo": ci(a_cnt[1:])[0], "a_cells_hi": ci(a_cnt[1:])[1], "a_met": bool(a_cnt[0] >= BEST_SHARE * ncell),
                   "a_mean_keep_bps": a_mean[0], "a_mean_keep_lo": ci(a_mean[1:])[0], "a_mean_keep_hi": ci(a_mean[1:])[1],
                   "b_regret_ref_bps": pt["xfit"][:, ir].mean(-1).mean(), "b_regret_regime_bps": pt["xfit"][:, j].mean(-1).mean(),
                   "b_rise_bps": b_rise[0], "b_rise_lo": ci(b_rise[1:])[0], "b_rise_hi": ci(b_rise[1:])[1], "b_markets_rising": int((rise_m > 0).sum()),
                   "b_markets_rise_ge_1": int((rise_m >= REGRET_RISE_BP).sum()), "b_met": bool(b_rise[0] >= REGRET_RISE_BP),
                   "met": bool(a_cnt[0] >= BEST_SHARE * ncell or b_rise[0] >= REGRET_RISE_BP) if r in T_REG else None,
                   "b_rise_mo_lo": ci(mo_b)[0], "b_rise_mo_hi": ci(mo_b)[1], "a_mean_keep_mo_lo": ci(mo_a)[0], "a_mean_keep_mo_hi": ci(mo_a)[1],
                   "b_rise_agent_mix_bps": float(rise_m[[MARKETS.index(m) for m in AM]].mean()),
                   "b_rise_latent_bps": float(rise_m[[MARKETS.index(m) for m in LAT]].mean()),
                   "rise_twap_cost_part_bps": float((pt["twap"][:, j] - pt["twap"][:, ir]).mean()),
                   "rise_best_cost_part_bps": float((pt["bestcost"][:, j] - pt["bestcost"][:, ir]).mean())})
    # figure series: regret per regime and size, and pooled over sizes
    return cells, pd.DataFrame(t1), pd.DataFrame(r1), stats


# ===================================================================== Run B: R2 and table (ii)
def run_b(df: pd.DataFrame, D: list, groups: dict):
    nm = len(MARKETS)
    cost, pols = {}, None
    for arm in ARMS:
        cost[arm], pols = cube(df, arm, REG)
    it, ip = pols.index(TWAP), pols.index(P0R)
    other = [i for i, p in enumerate(pols) if p not in (TWAP, P0R)]
    b = df[df["arm"].isin(ARMS[1:]) & df["regime"].isin(REG)].copy()
    b["pnl_bps"] = b["pred_pnl_ticks"] / (b["qty"] * b["arrival_mid"]) * 1e4
    b["fee_bps"] = b["pnl_bps"] - FEE_BP * b["pred_volume"] / b["qty"]
    b["trig"] = b["trig_task"].astype(float)
    per_arm = {}
    for arm in ARMS[1:]:
        per_arm[arm] = {c: cube(b, arm, REG, c, pols)[0] for c in ("pnl_bps", "fee_bps", "trig")}
    # quantity -> array [market, regime, size, seed] per arm
    Q = {}
    for arm in ARMS[1:]:
        P = per_arm[arm]
        Q[arm] = {"pnl_twap": P["pnl_bps"][..., it], "fee_twap": P["fee_bps"][..., it], "pnl_p0r": P["pnl_bps"][..., ip], "fee_p0r": P["fee_bps"][..., ip],
                  "pnl_all": P["pnl_bps"].mean(-1), "trig_twap": P["trig"][..., it], "trig_p0r": P["trig"][..., ip], "trig_other": P["trig"][..., other].mean(-1),
                  "twap_rise": cost[arm][..., it] - cost["off"][..., it], "p0r_rise": cost[arm][..., ip] - cost["off"][..., ip],
                  "p0r_minus_twap": cost[arm][..., ip] - cost[arm][..., it]}
    keys = list(Q[ARMS[1]].keys())
    # per draw: market means [arm][key] -> [market, regime, size]
    M = []
    for _, sid, _ in D:
        M.append({arm: {k: np.take_along_axis(Q[arm][k], sid.reshape(nm, 1, 1, N_SEED), 3).mean(3) for k in keys} for arm in ARMS[1:]})
    pt = M[0]
    # per-market rows with seed-only intervals
    rows = []
    for arm in ARMS[1:]:
        for i, m in enumerate(MARKETS):
            for j, r in enumerate(REG):
                for k, f in enumerate(SIZES):
                    row = {"arm": arm, "market": m, "family": fam(m), "regime": r, "size_frac": f}
                    for key in keys:
                        xs = np.array([M[d][arm][key][i, j, k] for d in range(1, len(D))])
                        row[key], row[key + "_lo"], row[key + "_hi"] = pt[arm][key][i, j, k], *ci(xs)
                    rows.append(row)
    per_market = pd.DataFrame(rows)

    def pooled(sel_name: str | None):
        out = []
        for arm in ARMS[1:]:
            for j, r in enumerate(REG):
                for k, f in enumerate(SIZES):
                    row = {"group": sel_name or "all", "arm": arm, "regime": r, "size_frac": f}
                    for key in keys:
                        v = []
                        for d in range(len(D)):
                            mk = D[d][2][sel_name] if sel_name else D[d][0]
                            v.append(M[d][arm][key][mk, j, k].mean())
                        v = np.array(v)
                        row[key], row[key + "_lo"], row[key + "_hi"] = v[0], *ci(v[1:])
                    mk0 = D[0][2][sel_name] if sel_name else D[0][0]
                    rr = pt[arm]["twap_rise"][mk0, j, k]
                    row["markets"] = len(mk0)
                    row["markets_twap_rise_ge_1"] = int((rr >= R2_RISE_BP).sum())
                    row["markets_pnl_twap_ge_0"] = int((pt[arm]["pnl_twap"][mk0, j, k] >= 0).sum())
                    cnt = np.array([(M[d][arm]["twap_rise"][(D[d][2][sel_name] if sel_name else D[d][0]), j, k] >= R2_RISE_BP).sum() for d in range(1, len(D))])
                    row["markets_twap_rise_ge_1_lo"], row["markets_twap_rise_ge_1_hi"] = ci(cnt)
                    out.append(row)
        return out

    pool = pd.DataFrame(pooled(None) + [x for g in groups for x in pooled(g)])
    # R2 per regime, 15%, rational arms
    r2 = []
    k15 = SIZES.index(0.15)
    for r in REG:
        for arm in RATIONAL:
            p = pool[(pool["group"] == "all") & (pool["arm"] == arm) & (pool["regime"] == r) & (pool["size_frac"] == 0.15)].iloc[0]
            a_ok, n_b = p["pnl_twap"] >= 0.0, int(p["markets_twap_rise_ge_1"])
            j = REG.index(r)
            r2.append({"regime": r, "arm": arm, "judged": r in T_REG, "markets": nm, "a_pooled_pnl_vs_twap_bps": p["pnl_twap"], "a_lo": p["pnl_twap_lo"],
                       "a_hi": p["pnl_twap_hi"], "a_met": bool(a_ok), "b_markets_twap_rise_ge_1": n_b, "b_needed": N_R2, "b_met": bool(n_b >= N_R2),
                       "passes": bool(a_ok and n_b >= N_R2) if r in T_REG else None, "fee_pooled_pnl_vs_twap_bps": p["fee_twap"],
                       "fee_lo": p["fee_twap_lo"], "fee_hi": p["fee_twap_hi"], "fee_passes": bool(p["fee_twap"] >= 0 and n_b >= N_R2),
                       "mean_twap_rise_bps": p["twap_rise"], "mean_twap_rise_lo": p["twap_rise_lo"], "mean_twap_rise_hi": p["twap_rise_hi"],
                       "max_market_twap_rise_bps": float(pt[arm]["twap_rise"][:, j, k15].max()),
                       "markets_pnl_twap_ge_0": int(p["markets_pnl_twap_ge_0"])})
    return per_market, pool, pd.DataFrame(r2)


# ===================================================================== gap sensitivity (iv)
def gap_table(cells: pd.DataFrame, stats: list, D: list, cal: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    c = cells[cells["regime"].isin(["T_small", "T_small_nogap"])]
    w = c.pivot_table(index=["market", "family", "size_frac"], columns="regime",
                      values=["twap_cost_bps", "twap_regret_crossfit_bps"], aggfunc="first")
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.reset_index()
    bp = c.pivot_table(index=["market", "size_frac"], columns="regime", values="best_policy", aggfunc="first").reset_index()
    w = w.merge(bp.rename(columns={"T_small": "best_T_small", "T_small_nogap": "best_nogap"}), on=["market", "size_frac"])
    ca = cal[cal["regime"].isin(["T_small", "T_small_nogap"])].pivot_table(index="market", columns="regime", values=["depth_per_bp", "spread_bps", "tob_over_v10"])
    ca.columns = [f"{a}_{b}" for a, b in ca.columns]
    w = w.merge(ca.reset_index(), on="market")
    calibrated = {m: bool(CFG["configs"][m]["T_small_nogap"]["calibrated"]) for m in MARKETS}
    w["nogap_calibrated"] = w["market"].map(calibrated)
    # summary over calibrated (latent) markets, market bootstrap within them
    jn, js = REG_A.index("T_small_nogap"), REG_A.index("T_small")
    ok = [i for i, m in enumerate(MARKETS) if calibrated[m]]
    rng = np.random.default_rng(BOOT_SEED + 1)  # descriptive only; separate stream so the rule's draws are untouched
    summ = []
    for k, f in enumerate(SIZES):
        for key, lab in (("xfit", "twap_regret_crossfit_bps"), ("twap", "twap_cost_bps")):
            pt = (stats[0][key][ok, jn, k] - stats[0][key][ok, js, k]).mean()
            bs = []
            for d in range(1, len(D)):
                mk = np.array(ok)[rng.integers(0, len(ok), len(ok))]
                bs.append((stats[d][key][mk, jn, k] - stats[d][key][mk, js, k]).mean())
            summ.append({"markets": "calibrated (latent)", "n": len(ok), "size_frac": f, "quantity": f"{lab}: no gaps minus native",
                         "value": pt, "lo": ci(bs)[0], "hi": ci(bs)[1]})
    return w, pd.DataFrame(summ)


# ===================================================================== figure
def figure(t1: pd.DataFrame, pool: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # the paper's style (simrel/reports/paper_style.py on branch paper-figures), restated so this branch needs no import
    BLACK, BLUE, VERMILLION, GREEN, MUTED, INK = "#000000", "#0072B2", "#D55E00", "#009E73", "#4d4d4d", "#1f1f1f"
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIX Two Text", "STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "cm", "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.labelcolor": INK, "pdf.fonttype": 42, "savefig.bbox": None})
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.5))
    x = np.arange(len(REG))
    xl = ["10 bp\n(ref)", "4.33 bp\nT-large", "0.99 bp\nT-medium", "0.30 bp\nT-small"]

    def errpts(ax, xs, y, lo, hi, color, marker, label):
        ax.errorbar(xs, y, yerr=np.vstack([y - lo, hi - y]), fmt=marker, color=color, ms=4, mec="white", mew=0.5, elinewidth=1.0,
                    capsize=2, capthick=0.8, label=label, ls="-", lw=0.8, zorder=3)

    ax = axes[0]
    for f, col, mk, dx in ((0.05, BLUE, "o", -0.08), (0.15, BLACK, "s", 0.08)):
        d = t1[(t1["size_frac"] == f)].set_index("regime").loc[REG]
        errpts(ax, x + dx, d["twap_regret_crossfit_bps"].to_numpy(), d["lo"].to_numpy(), d["hi"].to_numpy(), col, mk, f"size {int(f * 100)}%")
    ax.axhline(0, color=MUTED, lw=0.6, zorder=1)
    ax.set_xticks(x, xl)
    ax.set_ylabel("bp")
    ax.grid(axis="y", alpha=0.3, lw=0.5, color="0.5")
    ax.set_title("(a) Always-TWAP regret, cross-fitted", loc="left")
    ax.legend(loc="upper left")
    ax = axes[1]
    for arm, col, mk, dx in (("rational_medium", GREEN, "^", -0.08), ("rational_strong", VERMILLION, "D", 0.08)):
        d = pool[(pool["group"] == "all") & (pool["arm"] == arm) & (pool["size_frac"] == 0.15)].set_index("regime").loc[REG]
        errpts(ax, x + dx, d["pnl_twap"].to_numpy(), d["pnl_twap_lo"].to_numpy(), d["pnl_twap_hi"].to_numpy(), col, mk, arm.replace("_", " "))
    ax.axhline(0, color=MUTED, lw=0.6, zorder=1)
    ax.set_xticks(x, xl)
    ax.set_ylabel("bp of order value")
    ax.grid(axis="y", alpha=0.3, lw=0.5, color="0.5")
    ax.set_title("(b) Predator P&L against TWAP, 15%", loc="left")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_small_tick.pdf", format="pdf")
    plt.close(fig)


# ===================================================================== LaTeX rows
def latex(r1: pd.DataFrame, r2: pd.DataFrame, t1: pd.DataFrame, pool: pd.DataFrame) -> str:
    def f(v, d=2):
        v = 0.0 if abs(v) < 0.5 * 10 ** -d else v
        return f"{v:+.{d}f}".replace("-", "$-$") if v < 0 else f"{v:.{d}f}"

    L = [r"\multicolumn{3}{l}{\emph{Small-tick markets}} \\"]
    L.append(r"Small-tick markets & Markets; ticks & 12 (6 agent-mix, 6 latent); 10, 4.33, 0.99, 0.30 bp \\")
    t = t1[t1["regime"].isin(REG)].groupby("regime")[["twap_regret_crossfit_bps"]].mean().loc[REG]
    L.append(r" & Always-TWAP regret, cross-fitted (bp), 10 bp $\to$ 0.30 bp & "
             + r" $\to$ ".join(f(v) for v in t["twap_regret_crossfit_bps"]) + r" \\")
    rr = r1.set_index("regime")
    L.append(r" & Rise in regret over 10 bp (rule: $\geq 1$ bp), T-large / medium / small & "
             + " / ".join(f"{f(rr.loc[r, 'b_rise_bps'])} [{f(rr.loc[r, 'b_rise_lo'])}, {f(rr.loc[r, 'b_rise_hi'])}]" for r in T_REG) + r" \\")
    L.append(r" & Cells where keeping the 10 bp best costs $\geq 0.5$ bp (rule: 12 of 24) & "
             + " / ".join(f"{int(rr.loc[r, 'a_cells_keep_ge_0_5'])}" for r in T_REG) + r" of 24 \\")
    q = r2.set_index(["regime", "arm"])
    for arm in RATIONAL:
        L.append(rf" & {arm.replace('_', ' ').capitalize()} P\&L against TWAP, 15\% (bp), T-large / medium / small & "
                 + " / ".join(f"{f(q.loc[(r, arm), 'a_pooled_pnl_vs_twap_bps'])}" for r in T_REG)
                 + " (with 0.3 bp fee: " + " / ".join(f"{f(q.loc[(r, arm), 'fee_pooled_pnl_vs_twap_bps'])}" for r in T_REG) + r") \\")
        L.append(rf" & Markets where TWAP's cost rises $\geq 1$ bp ({arm.split('_')[1]}; rule: 8 of 12) & "
                 + " / ".join(f"{int(q.loc[(r, arm), 'b_markets_twap_rise_ge_1'])}" for r in T_REG) + r" \\")
    nm = {"T_large": "T-large", "T_medium": "T-medium", "T_small": "T-small"}
    met1 = [f"{nm[r]}, criterion " + " and ".join(c for c, ok in (("(a)", rr.loc[r, "a_met"]), ("(b)", rr.loc[r, "b_met"])) if ok) for r in T_REG if rr.loc[r, "met"]]
    met2 = [nm[r] for r in T_REG if any(q.loc[(r, a), "passes"] for a in RATIONAL)]
    L.append(r" & R1 (TWAP's standing depends on tick) & " + ("met in " + ", ".join(met1) + "; not met elsewhere" if met1 else "not met in any regime") + r" \\")
    L.append(r" & R2 (predation pays at small tick) & " + ("met in " + ", ".join(met2) if met2 else "not met in any regime") + r" \\")
    return "\n".join(L) + "\n"


# ===================================================================== markdown tables (pasted into the report unchanged)
def fm(v, d=2) -> str:
    return "n/a" if v is None or not np.isfinite(v) else f"{v:+.{d}f}" if v < 0 else f"{v:.{d}f}"


def fci(v, lo, hi, d=2) -> str:
    return f"{fm(v, d)} [{fm(lo, d)}, {fm(hi, d)}]"


def spread_txt(cal: pd.DataFrame, regime: str, markets: list) -> str:
    x = cal[(cal["regime"] == regime) & cal["market"].isin(markets)]["spread_bps"]
    return f"{x.median():.1f} ({x.min():.1f}–{x.max():.1f})"


def tables_md(r1, r2, t1, pool, per_market, cal, gap, gsum, s34) -> str:
    L = []
    rr = r1.set_index("regime")
    L += ["### R1", "", "| Regime | (a) cells where keeping the 10 bp best costs ≥ 0.5 bp (need 12 of 24) | (a) mean keep cost, bp | "
          "(b) regret at 10 bp → regime, bp | (b) rise, bp (need ≥ 1.0) | (b) rise, market-only interval | markets rising / rising ≥ 1 bp | Met |", "|---|---|---|---|---|---|---|---|"]
    for r in REG:
        x = rr.loc[r]
        met = "reference (not judged)" if r == "ref" else ("**met**" if x["met"] else "not met")
        L.append(f"| {LAB[r]} | {int(x['a_cells_keep_ge_0_5'])} [{x['a_cells_lo']:.0f}, {x['a_cells_hi']:.0f}] | {fci(x['a_mean_keep_bps'], x['a_mean_keep_lo'], x['a_mean_keep_hi'])} | "
                 f"{fm(x['b_regret_ref_bps'])} → {fm(x['b_regret_regime_bps'])} | {fci(x['b_rise_bps'], x['b_rise_lo'], x['b_rise_hi'])} | "
                 f"[{fm(x['b_rise_mo_lo'])}, {fm(x['b_rise_mo_hi'])}] | "
                 f"{int(x['b_markets_rising'])} / {int(x['b_markets_rise_ge_1'])} of 12 | {met} |")
    L += ["", "### R2 (15%, spread-only costs; fee setting alongside, not deciding)", "",
          "| Regime | Spread, bp: median (range) | Arm | (a) pooled P&L against TWAP, bp | with 0.3 bp fee | (b) markets with TWAP rise ≥ 1 bp (need 8 of 12) | "
          "mean TWAP rise, bp | Passes |", "|---|---|---|---|---|---|---|---|"]
    for _, x in r2.iterrows():
        ps = "reference (not judged)" if x["regime"] == "ref" else ("**yes**" if x["passes"] else "no")
        L.append(f"| {LAB[x['regime']]} | {spread_txt(cal, x['regime'], MARKETS)} | {x['arm']} | {fci(x['a_pooled_pnl_vs_twap_bps'], x['a_lo'], x['a_hi'])} | "
                 f"{fci(x['fee_pooled_pnl_vs_twap_bps'], x['fee_lo'], x['fee_hi'])} | {int(x['b_markets_twap_rise_ge_1'])} | "
                 f"{fci(x['mean_twap_rise_bps'], x['mean_twap_rise_lo'], x['mean_twap_rise_hi'])} | {ps} |")
    # first descriptive breakdown: agent-mix T-small, per market, 15%
    c = cal.set_index(["market", "regime"])
    L += ["", "### Agent-mix T-small markets, per market, 15% (descriptive)", "",
          "Spread and top of book: check-seed calibration episodes (48 seeds). Intervals per market: seeds only. "
          "Pooled rows: market bootstrap within the group.", "",
          "| Market | Spread, bp | Top of book / 10-min volume | Arm | TWAP trigger rate | P&L against TWAP, bp | with fee | TWAP cost rise, bp | "
          "Same market at 10 bp: P&L, bp (spread bp) |", "|---|---|---|---|---|---|---|---|---|"]
    pm = per_market[(per_market["size_frac"] == 0.15)].set_index(["arm", "market", "regime"])
    for m in AM + ["XST_l04"]:
        for arm in ["rational_medium", "rational_strong", "aggressive_strong"]:
            x, y = pm.loc[(arm, m, "T_small")], pm.loc[(arm, m, "ref")]
            L.append(f"| {m} | {c.loc[(m, 'T_small'), 'spread_bps']:.2f} | {c.loc[(m, 'T_small'), 'tob_over_v10']:.4f} | {arm} | {x['trig_twap']:.2f} | "
                     f"{fci(x['pnl_twap'], x['pnl_twap_lo'], x['pnl_twap_hi'])} | {fm(x['fee_twap'])} | {fci(x['twap_rise'], x['twap_rise_lo'], x['twap_rise_hi'])} | "
                     f"{fm(y['pnl_twap'])} ({c.loc[(m, 'ref'), 'spread_bps']:.1f}) |")
        if m == AM[-1]:
            L.append("| *(latent market with top of book ≤ 0.0121:)* | | | | | | | | |")
    for g, lab in (("agent-mix T-small", "Pooled, six agent-mix"), ("T-small top of book <= 0.0121", "Pooled, top of book ≤ 0.0121 (six agent-mix + XST_l04)")):
        mk = AM if g == "agent-mix T-small" else AM + ["XST_l04"]
        for arm in ["rational_medium", "rational_strong", "aggressive_strong"]:
            x = pool[(pool["group"] == g) & (pool["arm"] == arm) & (pool["regime"] == "T_small") & (pool["size_frac"] == 0.15)].iloc[0]
            y = pool[(pool["group"] == g) & (pool["arm"] == arm) & (pool["regime"] == "ref") & (pool["size_frac"] == 0.15)].iloc[0]
            L.append(f"| **{lab}** | {spread_txt(cal, 'T_small', mk)} | | {arm} | {x['trig_twap']:.2f} | {fci(x['pnl_twap'], x['pnl_twap_lo'], x['pnl_twap_hi'])} | "
                     f"{fm(x['fee_twap'])} | {fci(x['twap_rise'], x['twap_rise_lo'], x['twap_rise_hi'])}; {int(x['markets_twap_rise_ge_1'])} of {len(mk)} ≥ 1 bp | "
                     f"{fci(y['pnl_twap'], y['pnl_twap_lo'], y['pnl_twap_hi'])} |")
    # (i)
    L += ["", "### (i) Always-TWAP regret and the best strategy", "",
          "| Regime | Size | Regret, cross-fitted, bp [plan interval] [market-only] | Change vs 10 bp, bp [plan] [market-only] | Regret, in-sample, bp | "
          "Most frequent best (markets of 12) | Cells whose best differs from 10 bp | Randomised TWAP minus TWAP, bp |", "|---|---|---|---|---|---|---|---|"]
    for _, x in t1[t1["regime"].isin(REG)].iterrows():
        change = "—"
        if x["regime"] != "ref":
            change = f"{fci(x['change_vs_ref_bps'], x['change_lo'], x['change_hi'])} [{fm(x['change_mo_lo'])}, {fm(x['change_mo_hi'])}]"
        L.append(f"| {LAB[x['regime']]} | {int(x['size_frac'] * 100)}% | {fci(x['twap_regret_crossfit_bps'], x['lo'], x['hi'])} [{fm(x['mo_lo'])}, {fm(x['mo_hi'])}] | "
                 f"{change} | {fm(x['twap_regret_plain_bps'])} | "
                 f"{x['modal_best']} ({int(x['modal_best_count'])}) | {int(x['best_differs_from_ref']) if x['regime'] != 'ref' else '—'} of 12 | "
                 f"{fci(x['p0r_minus_twap_bps'], x['p0r_lo'], x['p0r_hi'])} |")
    # (ii)
    for f in (0.15, 0.05):
        L += ["", f"### (ii) Predator, {int(f * 100)}%, all 12 markets", "",
              "| Regime | Spread, bp | Arm | Trigger rate: TWAP / rand. TWAP / others | P&L against TWAP, bp | with fee | P&L against rand. TWAP, bp | "
              "TWAP cost rise, bp | Rand. TWAP cost rise, bp | Markets TWAP rise ≥ 1 bp |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in REG:
            for arm in ARMS[1:]:
                x = pool[(pool["group"] == "all") & (pool["arm"] == arm) & (pool["regime"] == r) & (pool["size_frac"] == f)].iloc[0]
                L.append(f"| {LAB[r]} | {spread_txt(cal, r, MARKETS)} | {arm} | {x['trig_twap']:.2f} / {x['trig_p0r']:.2f} / {x['trig_other']:.2f} | "
                         f"{fci(x['pnl_twap'], x['pnl_twap_lo'], x['pnl_twap_hi'])} | {fm(x['fee_twap'])} | {fci(x['pnl_p0r'], x['pnl_p0r_lo'], x['pnl_p0r_hi'])} | "
                         f"{fci(x['twap_rise'], x['twap_rise_lo'], x['twap_rise_hi'])} | {fci(x['p0r_rise'], x['p0r_rise_lo'], x['p0r_rise_hi'])} | "
                         f"{int(x['markets_twap_rise_ge_1'])} |")
    # (iii)
    if s34 is not None:
        L += ["", "### (iii) S3 and S4 at 30 s against the real-stock Split A group medians (C-filtered, whole day)", "",
              "| Regime | Family | S3, bp per unit: median (range) over 6 markets | Real group S3 median [95%] | S4, bp: median (range) | "
              "Real group S4 median [95%] | Markets with S3 > 0 | Markets with S4 < 0 |", "|---|---|---|---|---|---|---|---|"]
        for r in REG:
            for fam_ in ("agent-mix", "latent"):
                x = s34[(s34["regime"] == r) & (s34["family"] == fam_)]
                real3 = real4 = "—"
                if r in SPLIT_GROUP:
                    y = x.iloc[0]
                    real3 = f"{y['real_med_S3_bp']:.3f} [{y['real_med_S3_bp_lo']:.3f}, {y['real_med_S3_bp_hi']:.3f}] ({y['real_group']}, n = {int(y['real_n'])})"
                    real4 = f"{y['real_med_S4_bp']:.3f} [{y['real_med_S4_bp_lo']:.3f}, {y['real_med_S4_bp_hi']:.3f}]"
                L.append(f"| {LAB[r]} | {fam_} | {x['S3_bp'].median():.3f} ({x['S3_bp'].min():.3f} to {x['S3_bp'].max():.3f}) | {real3} | "
                         f"{x['S4_bp'].median():.3f} ({x['S4_bp'].min():.3f} to {x['S4_bp'].max():.3f}) | {real4} | {int((x['S3_bp'] > 0).sum())} | {int((x['S4_bp'] < 0).sum())} |")
    # (iv)
    L += ["", "### (iv) Gap sensitivity, T-small, off arm", "",
          "| Market | No-gap variance check | Depth per bp: native → no gaps | Spread, bp: native → no gaps | Size | TWAP regret, cross-fitted: native → no gaps | "
          "Best: native → no gaps |", "|---|---|---|---|---|---|---|"]
    for _, x in gap.sort_values(["nogap_calibrated", "market", "size_frac"], ascending=[False, True, True]).iterrows():
        L.append(f"| {x['market']} | {'passes' if x['nogap_calibrated'] else 'fails (uncalibrated)'} | {x['depth_per_bp_T_small']:.0f} → {x['depth_per_bp_T_small_nogap']:.0f} | "
                 f"{x['spread_bps_T_small']:.2f} → {x['spread_bps_T_small_nogap']:.2f} | {int(x['size_frac'] * 100)}% | "
                 f"{fm(x['twap_regret_crossfit_bps_T_small'])} → {fm(x['twap_regret_crossfit_bps_T_small_nogap'])} | {x['best_T_small']} → {x['best_nogap']} |")
    L += ["", "Summary over the six calibrated (latent) markets, market bootstrap:", "", "| Size | Quantity | Value [95%] |", "|---|---|---|"]
    for _, x in gsum.iterrows():
        L.append(f"| {int(x['size_frac'] * 100)}% | {x['quantity']} | {fci(x['value'], x['lo'], x['hi'])} |")
    return "\n".join(L) + "\n"


# ===================================================================== main
def report() -> None:
    AN.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 400)
    df = load_runs()
    cal = calib_stats()
    cal.to_csv(AN / "calib_per_market.csv", index=False)
    ts = cal[cal["regime"] == "T_small"].set_index("market")
    groups = {"agent-mix T-small": AM, "T-small top of book <= 0.0121": [m for m in MARKETS if ts.loc[m, "tob_over_v10"] <= LIQUID["tob_over_v10"]]}
    gi = {k: [MARKETS.index(m) for m in v] for k, v in groups.items()}
    D = draws(gi)
    cells, t1, r1, stats = run_a(df, D)
    cells.to_csv(AN / "runA_cells.csv", index=False)
    t1.to_csv(AN / "table_i_regret.csv", index=False)
    r1.to_csv(AN / "rule_R1.csv", index=False)
    per_market, pool, r2 = run_b(df, D, gi)
    per_market.to_csv(AN / "runB_per_market.csv", index=False)
    pool.to_csv(AN / "table_ii_predator.csv", index=False)
    r2.to_csv(AN / "rule_R2.csv", index=False)
    gap, gsum = gap_table(cells, stats, D, cal)
    gap.to_csv(AN / "table_iv_gaps.csv", index=False)
    gsum.to_csv(AN / "table_iv_gaps_summary.csv", index=False)
    s34 = None
    if all((S3S4_DIR / f"{m}_{r}.pkl").exists() for m in MARKETS for r in REG):
        s34 = s3s4_table()
        s34.to_csv(AN / "table_iii_s3s4.csv", index=False)
    else:
        print("S3/S4 episodes missing: run the s3s4 stage first")
    figure(t1, pool)
    (AN / "tab_robust_small_tick.tex").write_text(latex(r1, r2, t1, pool))
    (AN / "tables.md").write_text(tables_md(r1, r2, t1, pool, per_market, cal, gap, gsum, s34))
    print("groups:", {k: v for k, v in groups.items()})
    print("\nR1\n", r1.round(3).to_string(index=False))
    print("\nR2\n", r2.round(3).to_string(index=False))
    print("\n(i)\n", t1.round(2).to_string(index=False))
    print("\n(ii) all\n", pool[pool.group == "all"][["arm", "regime", "size_frac", "trig_twap", "trig_p0r", "trig_other", "pnl_twap", "pnl_twap_lo", "pnl_twap_hi",
                                                    "fee_twap", "pnl_p0r", "fee_p0r", "twap_rise", "twap_rise_lo", "twap_rise_hi", "p0r_rise", "p0r_minus_twap",
                                                    "markets_twap_rise_ge_1"]].round(2).to_string(index=False))
    print(latex(r1, r2, t1, pool))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "s3s4":
        run_s3s4(int(sys.argv[2]) if len(sys.argv) > 2 else 7)
    else:
        report()
