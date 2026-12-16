"""
Small-tick pilot, step 2: L placement grid, T-regime check, volatility matching and the calibration gate
(plan sections 5 and 8). Calibration statistics only: no strategy, cost or predator is run here.

    python simrel/experiments/small_tick_pilot_calib.py gate [procs]     grid, T check, then the gate in draw order
    python simrel/experiments/small_tick_pilot_calib.py timing [procs]   timing jobs (seeds 90000-90002), wall time only

Every unit of work is cached under results/simrel/small_tick_pilot/raw/calib/ (git-ignored), so a restart resumes.
Summary tables go to results/simrel/small_tick_pilot/calib/.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from simrel.experiments import small_tick_pilot as S  # noqa: E402

CAL = S.OUT / "calib"
RAWC = S.RAW / "calib"
N_GRID_SEEDS = 48  # L grid and T check: calibration seeds 20000-20047
N_KEEP, MIN_KEEP = 6, 4
TOL, EQ_LO, EQ_HI = 0.02, 0.80, 1.25
SPREAD_TOL = 0.25
L_SPREAD_MAX = S.L_TARGETS["spread_ticks"] * (1 + SPREAD_TOL)
L_TOB = (S.L_TARGETS["tob_over_v10"] * (1 - SPREAD_TOL), S.L_TARGETS["tob_over_v10"] * (1 + SPREAD_TOL))
POOL = None
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{(time.time() - T0) / 60:7.1f} min] {msg}", flush=True)


def cached(name: str, make):
    RAWC.mkdir(parents=True, exist_ok=True)
    path = RAWC / f"{name}.pkl"
    if path.exists():
        return pickle.load(open(path, "rb"))
    val = make()
    tmp = path.with_suffix(".tmp")
    pickle.dump(val, open(tmp, "wb"))
    tmp.replace(path)
    return val


def episodes(market, kw, fund_vol, seed0, n):
    return POOL.map(S.passive_job, [(market, kw, fund_vol, seed0 + s) for s in range(n)], chunksize=2)


def twins(market, regime, kw, fund_vol):
    return POOL.map(S.twin_job, [(market, regime, kw, fund_vol, S.SEED_VIAB + s) for s in range(S.N_VIAB)], chunksize=1)


def fam_of(m):
    return S.DRAWS[m][0]


def base_vol(m):
    return float(S.DRAWS[m][1]["fund_vol"])


# ---- reference
def ref_viability(m):
    return cached(f"viab_{m}_ref", lambda: S.viability(twins(m, "ref", {}, None)))


def ref_passive(m, which):
    seed0, n = (S.SEED_CAL, S.N_CAL) if which == "cal" else (S.SEED_CHECK, S.N_CHECK)
    return cached(f"pass_{m}_ref_{which}", lambda: episodes(m, {}, None, seed0, n))


# ---- volatility matching (fund_vol in reference units, ticks of 10 bp per sqrt(second))
def match(m, regime, kw, target):
    """Secant search in x = fund_vol^2 on the 192 calibration seeds, as lambda_world.match_fund_vol, with one addition:
    when the regime's variance is below the target at the market's own fund_vol, the bracket is extended upward
    (fund_vol raised) instead of stopping."""
    evals = []

    def f(x):
        fv = float(np.sqrt(max(x, 0.0)))
        rows = cached(f"pass_{m}_{regime}_cal_{fv:.10f}", lambda: episodes(m, kw, fv, S.SEED_CAL, S.N_CAL))
        r = S.return_var_bp(rows) / target
        evals.append((fv, r))
        log(f"    {m} {regime} fund_vol {fv:.5f} -> ratio {r:.4f}")
        return r - 1.0

    def out(x, feasible=True, matched=True):
        fv = float(np.sqrt(max(x, 0.0)))
        return {"fund_vol": fv, "ratio_cal": dict(evals)[fv], "feasible": feasible, "matched": matched, "evals": list(evals)}

    hi = base_vol(m) ** 2
    f_hi = f(hi)
    if abs(f_hi) <= TOL:
        return out(hi)
    if f_hi > 0:
        lo, f_lo = 0.0, f(0.0)
        if f_lo > TOL:
            return out(lo, feasible=False, matched=False)
        if abs(f_lo) <= TOL:
            return out(lo)
    else:  # below target: raise fund_vol until the target is bracketed (at most three expansions, x <= 25 x own)
        lo, f_lo = hi, f_hi
        for _ in range(3):
            x = min(lo / max(1.0 + f_lo, 0.05) * 1.1, 25.0 * base_vol(m) ** 2)
            fx = f(x)
            if abs(fx) <= TOL:
                return out(x)
            if fx > 0:
                hi, f_hi = x, fx
                break
            lo, f_lo = x, fx
        else:
            return out(lo, feasible=False, matched=False)
    best = (abs(f_hi), hi) if abs(f_hi) < abs(f_lo) else (abs(f_lo), lo)
    for _ in range(6):
        x = lo - f_lo * (hi - lo) / (f_hi - f_lo)
        x = min(max(x, lo + 0.02 * (hi - lo)), hi - 0.02 * (hi - lo))
        fx = f(x)
        if abs(fx) < best[0]:
            best = (abs(fx), x)
        if abs(fx) <= TOL:
            return out(x)
        if fx > 0:
            hi, f_hi = x, fx
        else:
            lo, f_lo = x, fx
    return out(best[1], matched=False)


def gate_regime(m, regime, kw):
    """Match, check, viability, gate for one market and regime. Returns a row with every gate and its reason."""
    def make():
        ref_cal, ref_chk = ref_passive(m, "cal"), ref_passive(m, "chk")
        target = S.return_var_bp(ref_cal)
        res = match(m, regime, kw, target)
        fv = res["fund_vol"]
        chk = episodes(m, kw, fv, S.SEED_CHECK, S.N_CHECK)
        ratio, lo, hi = S.ratio_ci(chk, ref_chk)
        st, st_ref = S.summarise(chk), S.summarise(ref_chk)
        v = S.viability(twins(m, regime, kw, fv))
        row = {"market": m, "family": fam_of(m), "regime": regime, "tick_bp": S.tick_bp(regime), "fund_vol_own": base_vol(m),
               "fund_vol": fv, "matched_2pct": res["matched"], "feasible": res["feasible"], "n_evals": len(res["evals"]),
               "ratio_cal": res["ratio_cal"], "ratio_check": ratio, "check_lo": lo, "check_hi": hi,
               **{f"{k}": st[k] for k in ("spread_ticks", "spread_bps", "tob_over_v10", "tob", "v10", "depth_per_bp", "gap_rate",
                                          "one_sided_share", "wild_share", "episode_wall_s")},
               "ref_spread_bps": st_ref["spread_bps"], "ref_spread_ticks": st_ref["spread_ticks"], "ref_tob_over_v10": st_ref["tob_over_v10"],
               "ref_depth_per_bp": st_ref["depth_per_bp"], "ref_gap_rate": st_ref["gap_rate"],
               **v}
        return row, chk

    row, _ = cached(f"gate_{m}_{regime}", make)
    reasons = []
    if row["fail_share"] > 0.5:
        reasons.append("not viable")
    elif not row["viable"]:
        reasons.append("collapse (wild moves)")
    if not (row["feasible"] and row["check_lo"] >= EQ_LO and row["check_hi"] <= EQ_HI):
        reasons.append("variance not matched")
    if regime == "L":
        if not row["spread_ticks"] <= L_SPREAD_MAX:
            reasons.append("spread")
        if not (L_TOB[0] <= row["tob_over_v10"] <= L_TOB[1]):
            reasons.append("top of book")
    else:
        if abs(row["spread_bps"] / row["ref_spread_bps"] - 1.0) > SPREAD_TOL:
            reasons.append("spread")
    row = dict(row)
    row["passes"] = not reasons
    row["reasons"] = "; ".join(reasons)
    return row


# ---- L grid and T check (first three viable draws of each family)
def first_viable(fam, n=3):
    out = []
    for m in [k for k in S.DRAWS if fam_of(k) == fam]:
        v = ref_viability(m)
        log(f"  reference viability {m}: viable={v['viable']} fail={v['fail_share']:.2f} wild={v['wild_twin_share']:.2f} volume={v['volume']:.0f}")
        if v["viable"]:
            out.append(m)
        if len(out) == n:
            break
    return out


def l_grid(fam, markets):
    settings = S.L_GRID if fam == "am" else [s for s in S.L_GRID if s["inside_prob"] == S.L_GRID[0]["inside_prob"]]
    rows = []
    for i, s in enumerate(settings):
        for m in markets:
            kw = S.regime_kw("L", fam, s)
            eps = cached(f"lgrid_{m}_{i:02d}", lambda: episodes(m, kw, None, S.SEED_CAL, N_GRID_SEEDS))
            st = S.summarise(eps)
            rows.append({"family": fam, "setting": i, **({k: v for k, v in s.items()} if fam == "am" else {"inside_prob": np.nan, **{k: v for k, v in s.items() if k != "inside_prob"}}),
                         "market": m, "spread_ticks": st["spread_ticks"], "tob_over_v10": st["tob_over_v10"], "var_bp2": st["var_bp2"],
                         "gap_rate": st["gap_rate"], "episode_wall_s": st["episode_wall_s"],
                         "sq_log_err": np.log(st["spread_ticks"] / S.L_TARGETS["spread_ticks"]) ** 2 + np.log(st["tob_over_v10"] / S.L_TARGETS["tob_over_v10"]) ** 2})
        log(f"  L grid {fam} setting {i}: {s}")
    df = pd.DataFrame(rows)
    tot = df.groupby("setting")["sq_log_err"].sum()
    best = int(tot.idxmin())
    chosen = {k: v for k, v in settings[best].items() if not (fam != "am" and k == "inside_prob")}
    return df, chosen, float(tot[best])


def t_check(fam, markets):
    rows = []
    for m in markets:
        ref = S.summarise(ref_passive(m, "cal")[: N_GRID_SEEDS])
        for reg in ("T_large", "T_medium", "T_small"):
            eps = cached(f"tcheck_{m}_{reg}", lambda: episodes(m, S.regime_kw(reg, fam), None, S.SEED_CAL, N_GRID_SEEDS))
            st = S.summarise(eps)
            rows.append({"family": fam, "market": m, "regime": reg, "tick_bp": S.tick_bp(reg), **st,
                         "ref_spread_bps": ref["spread_bps"], "ref_var_bp2": ref["var_bp2"], "ref_depth_per_bp": ref["depth_per_bp"],
                         "spread_bps_over_ref": st["spread_bps"] / ref["spread_bps"], "var_over_ref": st["var_bp2"] / ref["var_bp2"]})
        log(f"  T check {m} done")
    return pd.DataFrame(rows)


def gate(procs: int) -> None:
    global POOL
    CAL.mkdir(parents=True, exist_ok=True)
    POOL = Pool(procs)
    settings, grids, tchecks, log_rows, kept = {}, [], [], [], {}
    for fam in ("am", "latent"):
        log(f"family {fam}: first three viable draws")
        first = first_viable(fam)
        df, chosen, err = l_grid(fam, first)
        settings[fam] = {"setting": chosen, "sum_sq_log_err": err, "markets": first}
        grids.append(df)
        (CAL / "l_setting.json").write_text(json.dumps(settings, indent=2))
        log(f"  L setting frozen for {fam}: {chosen} (sum of squared log-errors {err:.3f})")
        tchecks.append(t_check(fam, first))
    pd.concat(grids).to_csv(CAL / "l_grid.csv", index=False)
    pd.concat(tchecks).to_csv(CAL / "t_check.csv", index=False)

    for fam in ("am", "latent"):
        kept[fam] = []
        for m in [k for k in S.DRAWS if fam_of(k) == fam]:
            if len(kept[fam]) >= N_KEEP:
                break
            v = ref_viability(m)
            if not v["viable"]:
                log_rows.append({"market": m, "family": fam, "regime": "ref", "passes": False,
                                 "reasons": "not viable" if v["fail_share"] > 0.5 else "collapse (wild moves)", **v})
                continue
            ok = True
            for reg in S.GATED:
                row = gate_regime(m, reg, S.regime_kw(reg, fam, settings[fam]["setting"]))
                log_rows.append(row)
                log(f"  {m} {reg}: passes={row['passes']} {row['reasons']} | ratio {row['ratio_check']:.3f} [{row['check_lo']:.3f}, {row['check_hi']:.3f}] "
                    f"spread {row['spread_ticks']:.2f} t / {row['spread_bps']:.2f} bp (ref {row['ref_spread_bps']:.2f}) tob/v10 {row['tob_over_v10']:.4f}")
                pd.DataFrame(log_rows).to_csv(CAL / "gate_log.csv", index=False)
                if not row["passes"]:
                    ok = False
                    break
            if ok:
                kept[fam].append(m)
            (CAL / "kept.json").write_text(json.dumps({"kept": kept, "l_setting": settings}, indent=2))
    pd.DataFrame(log_rows).to_csv(CAL / "gate_log.csv", index=False)
    stop = any(len(kept[f]) < MIN_KEEP for f in kept)
    (CAL / "kept.json").write_text(json.dumps({"kept": kept, "l_setting": settings, "stop_at_step_2": stop}, indent=2))
    log(f"kept: {kept}; stop at step 2: {stop}")
    POOL.close()


def _timed(args):
    """A truth job whose rows are discarded: only its wall time is kept (no cost or P&L leaves this function)."""
    t = time.time()
    rows = S.truth_job(args)
    n_failed = sum(1 for r in rows if r.get("failed"))
    return {"market": args[0], "regime": args[1], "arm": args[5], "seed": args[6], "wall_s": time.time() - t, "n_failed": n_failed}


def timing(procs: int) -> None:
    """3 timing jobs (seeds 90000-90002) per family, regime and arm type (Run A: off; Run B: rational_strong), on the
    first kept market of each family, or, if a family kept none, on its first viable draw at its own fund_vol."""
    k = json.loads((CAL / "kept.json").read_text())
    log_df = pd.read_csv(CAL / "gate_log.csv")
    jobs = []
    for fam in ("am", "latent"):
        m = k["kept"][fam][0] if k["kept"][fam] else k["l_setting"][fam]["markets"][0]
        setting = k["l_setting"][fam]["setting"]
        for reg in S.PRIMARY + list(S.VARIANTS):
            kw = S.regime_kw(reg, fam, setting)
            hit = log_df[(log_df.market == m) & (log_df.regime == reg)]
            fv = float(hit["fund_vol"].iloc[0]) if len(hit) and reg != "ref" and np.isfinite(hit["fund_vol"].iloc[0]) else None
            if reg == "ref":
                vol = ref_viability(m)["volume"]
            elif len(hit) and np.isfinite(hit["volume"].iloc[0]):
                vol = float(hit["volume"].iloc[0])
            else:
                vol = ref_viability(m)["volume"]
            for arm in ("off", "rational_strong"):
                if arm != "off" and reg in S.VARIANTS:
                    continue  # gap variants run the off arm only
                jobs += [(m, reg, kw, fv, vol, arm, S.SEED_TIMING + s) for s in range(3)]
    with Pool(procs) as pool:
        out = pool.map(_timed, jobs, chunksize=1)
    df = pd.DataFrame(out)
    df.to_csv(CAL / "timing.csv", index=False)
    print(df.groupby(["regime", "arm"])["wall_s"].mean().round(1).to_string())


if __name__ == "__main__":
    cmd = sys.argv[1]
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    if cmd == "gate":
        gate(procs)
    elif cmd == "timing":
        timing(procs)
