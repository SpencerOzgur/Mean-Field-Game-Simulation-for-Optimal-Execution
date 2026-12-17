"""
Small-tick pilot, calibration under addendum 1 (simrel/reports/small_tick_pilot_addendum1.md, commit 512c9b0).
Calibration statistics only: no strategy, cost or predator is run here (timing jobs keep wall time only).

    python simrel/experiments/small_tick_pilot_calib_a1.py gate [procs]
    python simrel/experiments/small_tick_pilot_calib_a1.py timing [procs]

Differences from step 2 (small_tick_pilot_calib.py), all from addendum 1:
  - T regimes gated on viability and variance only; spread, top of book, gaps, sidedness reported.
  - L grid extended (limit sizes x 0.25..3, noise market orders x 1, 1.5, 2); only points with each side of the book
    empty <= 5% in all three grid markets are eligible; L gate adds each side empty <= 5%.
  - fund_vol may be raised to at most 2 x the market's own value.
  - latent: a failed L check does not abandon the draw (L3 case 2); L3 case 1 decided at the grid.
Reference viability and reference passive episodes are reused from step 2's cache (same seeds, same computation).
New regime-level work is cached under raw/calib_a1/; summaries go to calib_a1/.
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
from simrel.experiments import small_tick_pilot_calib as C2  # noqa: E402  (step 2: reference caches, helpers)

CAL = S.OUT / "calib_a1"
RAWC = S.RAW / "calib_a1"
N_GRID_SEEDS, N_KEEP, MIN_KEEP = 48, 6, 4
TOL, EQ_LO, EQ_HI = 0.02, 0.80, 1.25
MAX_RAISE = 2.0  # fund_vol at most 2 x own
L_SPREAD_MAX = 1.25
L_TOB = (0.0091, 0.0151)
T_REGIMES = ["T_large", "T_medium", "T_small"]
POOL = None
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:7.1f} min] {msg}", flush=True)


def cached(name, make):
    RAWC.mkdir(parents=True, exist_ok=True)
    path = RAWC / f"{name}.pkl"
    if path.exists():
        return pickle.load(open(path, "rb"))
    val = make()
    tmp = path.with_suffix(".tmp")
    pickle.dump(val, open(tmp, "wb"))
    tmp.replace(path)
    return val


def episodes(m, kw, fv, seed0, n):
    return POOL.map(S.passive_job, [(m, kw, fv, seed0 + s) for s in range(n)], chunksize=2)


def twins(m, regime, kw, fv):
    return POOL.map(S.twin_job, [(m, regime, kw, fv, S.SEED_VIAB + s) for s in range(S.N_VIAB)], chunksize=1)


def fam_of(m):
    return S.DRAWS[m][0]


def own_vol(m):
    return float(S.DRAWS[m][1]["fund_vol"])


def setting_tag(s):
    return "_".join(f"{k}{v}" for k, v in sorted(s.items())) if s else "none"


# step 2 caches for the reference (identical computations: same seeds, same reference world)
def ref_viability(m):
    C2.POOL = POOL
    return C2.ref_viability(m)


def ref_passive(m, which):
    C2.POOL = POOL
    return C2.ref_passive(m, which)


def match(m, regime, kw, tag, target):
    """Secant in x = fund_vol^2 on the 192 calibration seeds (as the plan), raising allowed up to 2 x own."""
    evals = []
    cap = (MAX_RAISE * own_vol(m)) ** 2

    def f(x):
        fv = float(np.sqrt(max(x, 0.0)))
        rows = cached(f"pass_{m}_{regime}_{tag}_cal_{fv:.10f}", lambda: episodes(m, kw, fv, S.SEED_CAL, S.N_CAL))
        r = S.return_var_bp(rows) / target
        evals.append((fv, r))
        log(f"    {m} {regime} fund_vol {fv:.5f} -> ratio {r:.4f}")
        return r - 1.0

    def out(x, feasible=True, matched=True):
        fv = float(np.sqrt(max(x, 0.0)))
        return {"fund_vol": fv, "ratio_cal": dict(evals)[fv], "feasible": feasible, "matched": matched, "n_evals": len(evals)}

    hi = own_vol(m) ** 2
    f_hi = f(hi)
    if abs(f_hi) <= TOL:
        return out(hi)
    if f_hi > 0:
        lo, f_lo = 0.0, f(0.0)
        if f_lo > TOL:
            return out(lo, feasible=False, matched=False)
        if abs(f_lo) <= TOL:
            return out(lo)
    else:
        lo, f_lo = hi, f_hi
        for _ in range(3):
            if lo >= cap - 1e-15:
                return out(lo, feasible=False, matched=False)
            x = min(lo / max(1.0 + f_lo, 0.05) * 1.1, cap)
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


def gate_regime(m, regime, setting):
    fam = fam_of(m)
    kw = S.regime_kw(regime, fam, setting)
    tag = setting_tag(setting) if regime == "L" else "native"

    def make():
        ref_cal, ref_chk = ref_passive(m, "cal"), ref_passive(m, "chk")
        res = match(m, regime, kw, tag, S.return_var_bp(ref_cal))
        fv = res["fund_vol"]
        chk = episodes(m, kw, fv, S.SEED_CHECK, S.N_CHECK)
        ratio, lo, hi = S.ratio_ci(chk, ref_chk)
        st, st_ref = S.summarise(chk), S.summarise(ref_chk)
        v = S.viability(twins(m, regime, kw, fv))
        return {"market": m, "family": fam, "regime": regime, "setting": tag, "tick_bp": S.tick_bp(regime),
                "fund_vol_own": own_vol(m), "fund_vol": fv, "fund_vol_over_own": fv / own_vol(m), **res,
                "ratio_check": ratio, "check_lo": lo, "check_hi": hi,
                **{k: st[k] for k in ("spread_ticks", "spread_bps", "tob_over_v10", "tob", "v10", "depth_per_bp", "gap_rate",
                                      "one_sided_share", "bid_empty_share", "ask_empty_share", "wild_share", "episode_wall_s")},
                "ref_spread_bps": st_ref["spread_bps"], "ref_spread_ticks": st_ref["spread_ticks"],
                "ref_tob_over_v10": st_ref["tob_over_v10"], "ref_depth_per_bp": st_ref["depth_per_bp"], **v}

    row = dict(cached(f"gate_{m}_{regime}_{tag}", make))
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
        if max(row["bid_empty_share"], row["ask_empty_share"]) > S.MAX_EMPTY_SIDE:
            reasons.append("one-sided book")
    row["passes"], row["reasons"] = not reasons, "; ".join(reasons)
    return row


def first_viable(fam, n=3):
    out = []
    for m in [k for k in S.DRAWS if fam_of(k) == fam]:
        if ref_viability(m)["viable"]:
            out.append(m)
        if len(out) == n:
            break
    return out


def l_grid(fam, markets):
    settings = [s if fam == "am" else {k: v for k, v in s.items() if k != "inside_prob"}
                for s in S.L_GRID_A1 if fam == "am" or s["inside_prob"] == 0.4]
    rows = []
    for i, s in enumerate(settings):
        for m in markets:
            kw = S.regime_kw("L", fam, s)
            st = S.summarise(cached(f"lgrid_{m}_{setting_tag(s)}", lambda: episodes(m, kw, None, S.SEED_CAL, N_GRID_SEEDS)))
            rows.append({"family": fam, "setting": i, "tag": setting_tag(s), **s, "market": m,
                         **{k: st[k] for k in ("spread_ticks", "tob_over_v10", "var_bp2", "bid_empty_share", "ask_empty_share",
                                               "one_sided_share", "gap_rate", "episode_wall_s")},
                         "sq_log_err": np.log(st["spread_ticks"] / S.L_TARGETS["spread_ticks"]) ** 2
                         + np.log(st["tob_over_v10"] / S.L_TARGETS["tob_over_v10"]) ** 2})
        if i % 9 == 8:
            log(f"  L grid {fam}: {i + 1}/{len(settings)} points")
    df = pd.DataFrame(rows)
    df["two_sided"] = df[["bid_empty_share", "ask_empty_share"]].max(axis=1) <= S.MAX_EMPTY_SIDE
    df["tob_in_band"] = df["tob_over_v10"].between(*L_TOB)
    per = df.groupby("setting").agg(err=("sq_log_err", "sum"), eligible=("two_sided", "all"))
    elig = per[per["eligible"]]
    chosen = settings[int(elig["err"].idxmin())] if len(elig) else None
    l3_case1 = not bool((df["two_sided"] & df["tob_in_band"]).any())
    return df, chosen, (float(elig["err"].min()) if len(elig) else float("nan")), int(len(elig)), l3_case1


def gate(procs):
    global POOL
    CAL.mkdir(parents=True, exist_ok=True)
    POOL = Pool(procs)
    info, grids, rows = {}, [], []

    def save():
        pd.DataFrame(rows).to_csv(CAL / "gate_log.csv", index=False)
        (CAL / "kept.json").write_text(json.dumps(info, indent=2, default=str))

    for fam in ("am", "latent"):
        first = first_viable(fam)
        df, chosen, err, n_elig, l3c1 = l_grid(fam, first)
        grids.append(df)
        pd.concat(grids).to_csv(CAL / "l_grid.csv", index=False)
        info[fam] = {"grid_markets": first, "l_setting": chosen, "sum_sq_log_err": err, "eligible_points": n_elig,
                     "l3_case1": l3c1 if fam == "latent" else None}
        log(f"  {fam}: L setting frozen {chosen} (err {err:.3f}, {n_elig} eligible points); L3 case 1: {l3c1 if fam == 'latent' else 'n/a'}")
        save()

    # agent mix: L, T-large, T-medium, T-small; abandon at first failing regime
    kept_am = []
    if info["am"]["l_setting"] is None:
        log("  agent mix: no eligible L grid point; L cannot be run")
    else:
        for m in [k for k in S.DRAWS if fam_of(k) == "am"]:
            if len(kept_am) >= N_KEEP:
                break
            if not ref_viability(m)["viable"]:
                rows.append({"market": m, "family": "am", "regime": "ref", "passes": False, "reasons": "not viable at reference"})
                continue
            ok = True
            for reg in ["L"] + T_REGIMES:
                r = gate_regime(m, reg, info["am"]["l_setting"] if reg == "L" else None)
                rows.append(r)
                log(f"  {m} {reg}: passes={r['passes']} {r['reasons']} | ratio {r['ratio_check']:.3f} [{r['check_lo']:.3f}, {r['check_hi']:.3f}] "
                    f"fv x{r['fund_vol_over_own']:.2f} spread {r['spread_ticks']:.2f} t / {r['spread_bps']:.2f} bp tob/v10 {r['tob_over_v10']:.4f} "
                    f"empty {r['bid_empty_share']:.3f}/{r['ask_empty_share']:.3f}")
                save()
                if not r["passes"]:
                    ok = False
                    break
            if ok:
                kept_am.append(m)
    info["am"]["kept"] = kept_am
    save()

    # latent
    lat = [k for k in S.DRAWS if fam_of(k) == "latent"]
    l3 = bool(info["latent"]["l3_case1"]) or info["latent"]["l_setting"] is None
    pass_all, pass_t = [], []
    for m in lat:
        if (not l3 and len(pass_all) >= N_KEEP) or (l3 and len(pass_t) >= N_KEEP):
            break
        if not ref_viability(m)["viable"]:
            rows.append({"market": m, "family": "latent", "regime": "ref", "passes": False, "reasons": "not viable at reference"})
            continue
        l_ok = None
        if not l3:
            r = gate_regime(m, "L", info["latent"]["l_setting"])
            rows.append(r)
            l_ok = r["passes"]
            log(f"  {m} L: passes={r['passes']} {r['reasons']} | ratio {r['ratio_check']:.3f} [{r['check_lo']:.3f}, {r['check_hi']:.3f}] "
                f"spread {r['spread_ticks']:.2f} t tob/v10 {r['tob_over_v10']:.4f} empty {r['bid_empty_share']:.3f}/{r['ask_empty_share']:.3f}")
            save()
        t_ok = True
        for reg in T_REGIMES:  # a failed L check does not abandon a latent draw (addendum 1, section 4)
            r = gate_regime(m, reg, None)
            rows.append(r)
            log(f"  {m} {reg}: passes={r['passes']} {r['reasons']} | ratio {r['ratio_check']:.3f} [{r['check_lo']:.3f}, {r['check_hi']:.3f}] fv x{r['fund_vol_over_own']:.2f}")
            save()
            if not r["passes"]:
                t_ok = False
                break
        if t_ok:
            pass_t.append(m)
            if l_ok:
                pass_all.append(m)
    if not l3 and len(pass_all) >= MIN_KEEP:
        kept_lat, case = pass_all[:N_KEEP], "none"
    else:
        kept_lat, case = pass_t[:N_KEEP], ("L3 case 1 (grid)" if l3 else "L3 case 2 (gate)")
    info["latent"].update({"kept": kept_lat, "pass_all_four": pass_all, "pass_t_regimes": pass_t, "l3": case})
    info["stop"] = len(kept_am) < MIN_KEEP or len(kept_lat) < MIN_KEEP
    save()
    log(f"agent mix kept {kept_am}; latent kept {kept_lat} ({case}); stop: {info['stop']}")
    POOL.close()


def _timed(args):
    t = time.time()
    rows = S.truth_job(args)
    return {"market": args[0], "regime": args[1], "arm": args[5], "seed": args[6], "wall_s": time.time() - t,
            "n_failed": sum(1 for r in rows if r.get("failed"))}


def timing(procs):
    """3 timing jobs (seeds 90000-90002) per family, regime and arm type on the first kept market of each family."""
    info = json.loads((CAL / "kept.json").read_text())
    g = pd.read_csv(CAL / "gate_log.csv")
    jobs = []
    for fam in ("am", "latent"):
        if not info[fam]["kept"]:
            continue
        m = info[fam]["kept"][0]
        regs = ["ref", "T_large", "T_medium", "T_small", "T_small_nogap"]
        if fam == "am" or info["latent"]["l3"] == "none":
            regs += ["L", "L_gaps"]
        for reg in regs:
            setting = info[fam]["l_setting"] if reg in ("L", "L_gaps") else None
            kw = S.regime_kw(reg, fam, setting)
            hit = g[(g.market == m) & (g.regime == S.VARIANTS.get(reg, reg))]
            fv = None if reg == "ref" or not len(hit) else float(hit["fund_vol"].iloc[0])  # variants: primary's value
            vol = ref_viability(m)["volume"] if reg == "ref" or not len(hit) else float(hit["volume"].iloc[0])
            for arm in ("off", "rational_strong"):
                if arm != "off" and reg in S.VARIANTS:
                    continue
                jobs += [(m, reg, kw, fv, vol, arm, S.SEED_TIMING + s) for s in range(3)]
    with Pool(procs) as pool:
        out = pool.map(_timed, jobs, chunksize=1)
    df = pd.DataFrame(out)
    df.to_csv(CAL / "timing.csv", index=False)
    print(df.groupby(["regime", "arm"])["wall_s"].mean().round(1).to_string())


if __name__ == "__main__":
    globals()[sys.argv[1]](int(sys.argv[2]) if len(sys.argv) > 2 else 7)
