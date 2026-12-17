"""
Small-tick pilot, calibration under addendum 2 (simrel/reports/small_tick_pilot_addendum2.md, commit b5365df).
Calibration statistics only.

    python simrel/experiments/small_tick_pilot_calib_a2.py gate [procs]

1. Agent mix: T-large, T-medium, T-small in draw order (XST_a01..a30), viability and variance gate (addendum 1 T2,
   fund_vol raised at most 2x), abandon a draw at its first failing regime, stop at 6 kept.
2. Latent keeps XST_l01..l06 (addendum 1 gate, reused from cache).
3. Gap variant T_small_nogap: variance-matched for every kept market (gated on the variance ratio only).
Writes results/simrel/small_tick_pilot/calib_a2/{gate_log.csv, variants.csv, run_config.json}.
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from simrel.experiments import small_tick_pilot as S  # noqa: E402
from simrel.experiments import small_tick_pilot_calib_a1 as A1  # noqa: E402

CAL = S.OUT / "calib_a2"
T_REGIMES = ["T_large", "T_medium", "T_small"]
LATENT_KEPT = [f"XST_l{k:02d}" for k in range(1, 7)]


def gate(procs):
    CAL.mkdir(parents=True, exist_ok=True)
    A1.POOL = Pool(procs)
    rows, kept_am = [], []
    for m in [k for k in S.DRAWS if S.DRAWS[k][0] == "am"]:
        if len(kept_am) >= 6:
            break
        if not A1.ref_viability(m)["viable"]:
            rows.append({"market": m, "family": "am", "regime": "ref", "passes": False, "reasons": "not viable at reference"})
            continue
        ok = True
        for reg in T_REGIMES:
            r = A1.gate_regime(m, reg, None)
            rows.append(r)
            A1.log(f"  {m} {reg}: passes={r['passes']} {r['reasons']} | ratio {r['ratio_check']:.3f} [{r['check_lo']:.3f}, {r['check_hi']:.3f}] "
                   f"fv x{r['fund_vol_over_own']:.2f} spread {r['spread_bps']:.2f} bp tob/v10 {r['tob_over_v10']:.4f}")
            pd.DataFrame(rows).to_csv(CAL / "gate_log.csv", index=False)
            if not r["passes"]:
                ok = False
                break
        if ok:
            kept_am.append(m)
    for m in LATENT_KEPT:  # addendum 1 results (cached)
        for reg in T_REGIMES:
            r = A1.gate_regime(m, reg, None)
            assert r["passes"], (m, reg)
            rows.append(r)
    pd.DataFrame(rows).to_csv(CAL / "gate_log.csv", index=False)
    markets = (kept_am if len(kept_am) >= 4 else []) + LATENT_KEPT
    A1.log(f"agent mix kept {kept_am}; markets used {markets}")

    # gap variant: variance matching and check only (descriptive arm)
    var_rows = []
    for m in markets:
        r = A1.gate_regime(m, "T_small_nogap", None)
        r["passes_variance_only"] = "variance not matched" not in r["reasons"]
        var_rows.append(r)
        A1.log(f"  {m} T_small_nogap: variance ok={r['passes_variance_only']} ratio {r['ratio_check']:.3f} [{r['check_lo']:.3f}, {r['check_hi']:.3f}] "
               f"depth/bp {r['depth_per_bp']:.1f} (ref {r['ref_depth_per_bp']:.1f})")
        pd.DataFrame(var_rows).to_csv(CAL / "variants.csv", index=False)
    A1.POOL.close()
    write_config(kept_am)


def write_config(kept_am=None):
    """run_config.json from gate_log.csv and variants.csv. Market selection uses only viability and variance in the three
    T regimes at native placement. The T-small no-gap variant is run for every market used; if its variance check
    failed, it runs at the closest fund_vol found and is flagged calibrated = False (uncalibrated: left out of the
    gap-sensitivity summary). Interpretation of addendum 2 section 3, decided before any strategy or predator result."""
    g = pd.read_csv(CAL / "gate_log.csv")
    v = pd.read_csv(CAL / "variants.csv")
    if kept_am is None:
        am = g[g.family == "am"]
        kept_am = [m for m in dict.fromkeys(am.market) if all(((am.market == m) & (am.regime == r) & (am.passes == True)).any() for r in T_REGIMES)]  # noqa: E712
    markets = (kept_am if len(kept_am) >= 4 else []) + LATENT_KEPT
    cfg = {"addendum": "small_tick_pilot_addendum2.md (b5365df)", "agent_mix_kept": kept_am, "latent_kept": LATENT_KEPT,
           "latent_only": len(kept_am) < 4, "markets": markets, "configs": {}}
    for m in markets:
        fam = S.DRAWS[m][0]
        c = {"ref": {"kw": {}, "fund_vol": None, "volume": A1.ref_viability(m)["volume"], "calibrated": True}}
        for reg in T_REGIMES:
            r = g[(g.market == m) & (g.regime == reg)].iloc[0]
            c[reg] = {"kw": S.regime_kw(reg, fam), "fund_vol": float(r["fund_vol"]), "volume": float(r["volume"]), "calibrated": True}
        r = v[v.market == m].iloc[0]
        c["T_small_nogap"] = {"kw": S.regime_kw("T_small_nogap", fam), "fund_vol": float(r["fund_vol"]), "volume": float(r["volume"]),
                              "calibrated": bool(r["passes_variance_only"])}
        cfg["configs"][m] = c
    (CAL / "run_config.json").write_text(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    globals()[sys.argv[1]](int(sys.argv[2]) if len(sys.argv) > 2 else 7)
