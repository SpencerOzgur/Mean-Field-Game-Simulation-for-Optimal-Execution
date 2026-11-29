"""
Exploratory follow-up on the TAQ check (simrel/reports/taq_check.md, section "Exploratory follow-up (after results)").
Written after the results of the pre-registered check were known; nothing here changes the plan, the verdict or any
committed result. New files only: results/simrel/goal2/taq_check/followup_*.csv.

    python simrel/experiments/taq_followup.py run [procs]     D - A, C-filtered, short horizons, local aggregate timing

C-filtered: all TAQ trades with Lee-Ready signs as in C (signed once on the full consolidated tape), minus (a) trades
with exchange code 'D' (FINRA TRF / ADF, off-exchange) and (b) trades whose sale condition contains any character other
than '@' (regular), ' ' (blank), 'F' (intermarket sweep) and 'I' (odd lot). Parent size = A's Q (in shares).
NBBO mid as in C.
"""

from __future__ import annotations

import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from simrel.data import lobster as L  # noqa: E402
from simrel.experiments import taq_check as T  # noqa: E402
from simrel.metrics import reversal as RV  # noqa: E402

OUT, RAW = T.OUT, T.RAW
KEEP_CHARS = set("@ FI")
SEED = 20261201
VARIANTS = ["A", "B", "C", "C_qA", "D", "Cf"]
DIFFS = [("D", "A"), ("Cf", "A"), ("C", "A"), ("C_qA", "A"), ("Cf", "C_qA")]


def regular(scond: pd.Series) -> np.ndarray:
    return np.array([set(s) <= KEEP_CHARS for s in scond.fillna("")], dtype=bool)


def cf_job(args):
    """C-filtered at every horizon for one stock-day, plus the codes dropped."""
    sym, day, qty = args
    warnings.filterwarnings("ignore")
    taq = T.load_taq(sym, day)
    tr, q = taq["trades"], taq["nbbo"]
    sign, _ = T.lee_ready(tr, q)
    t_ns, size = tr["t_ns"].to_numpy(np.int64), tr["size"].to_numpy(np.int64)
    off = (tr["ex"] == "D").fillna(False).to_numpy(bool)
    reg = regular(tr["tr_scond"])
    keep = ~off & reg
    bid, ask = T.nbbo_grid(q)
    trf = T.trades_array(t_ns[keep], (sign * size).astype(float)[keep])
    seg = (t_ns >= T.T0) & (t_ns < T.T1)
    drops = []
    sc = tr["tr_scond"].fillna("").to_numpy()
    for code in sorted(set(sc[seg & ~reg])):
        m = seg & ~reg & (sc == code)
        drops.append({"symbol": sym, "day": day, "reason": "sale condition", "tr_scond": code, "trades": int(m.sum()), "shares": int(size[m].sum()),
                      "shares_also_trf": int(size[m & off].sum())})
    drops.append({"symbol": sym, "day": day, "reason": "exchange D (TRF/ADF)", "tr_scond": "(any)", "trades": int((seg & off).sum()), "shares": int(size[seg & off].sum()),
                  "shares_also_trf": int(size[seg & off].sum())})
    drops.append({"symbol": sym, "day": day, "reason": "segment total", "tr_scond": "(all)", "trades": int(seg.sum()), "shares": int(size[seg].sum()), "shares_also_trf": 0})
    drops.append({"symbol": sym, "day": day, "reason": "kept (C-filtered)", "tr_scond": "(kept)", "trades": int((seg & keep).sum()), "shares": int(size[seg & keep].sum()),
                  "shares_also_trf": 0})
    hz = {h: T.compact(RV.segment_summary(bid, ask, trf, float(L.TICK), bin_s=float(h)), qty) for h in T.HORIZONS}
    return {"symbol": sym, "day": day, "variant": "Cf", **hz, "drops": drops}


def aggregates_job(args):
    """Only the binned aggregates (5 s and 30 s bins of volume and Lee-Ready signed volume, 5 s grid of NBBO mid) from the
    raw parquet files; timed with and without reading the files."""
    sym, day = args
    t0 = time.perf_counter()
    taq = T.load_taq(sym, day)
    t1 = time.perf_counter()
    tr, q = taq["trades"], taq["nbbo"]
    sign, _ = T.lee_ready(tr, q)
    t_ns, size = tr["t_ns"].to_numpy(np.int64), tr["size"].to_numpy(np.int64)
    x = T.trades_array(t_ns, (sign * size).astype(float))
    out = {}
    for b in (5.0, 30.0):
        out[b] = RV.bin_flows(x, int(round(T.R.DAY_LEN_S / b)), b)
    bid, ask = T.nbbo_grid(q)
    mid = 0.5 * (bid + ask)
    t2 = time.perf_counter()
    return {"symbol": sym, "day": day, "seconds_read_filter": t1 - t0, "seconds_aggregate": t2 - t1, "seconds_total": t2 - t0,
            "bins": {"vol5": out[5.0][0], "sv5": out[5.0][1], "vol30": out[30.0][0], "sv30": out[30.0][1], "mid5": mid}}


def _ci(v):
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def stats(segs: list, lot: int) -> tuple[float, float]:
    """S3 slope (pooled, as RV.s3) and S4 (mean over windows) of a list of horizon summaries."""
    return RV.s3(segs, "s3_x")[0], float(np.concatenate([s[f"gap_{lot}"] for s in segs]).mean())


def run(procs: int) -> None:
    from simrel.experiments.run_reference import pool_map

    days = sorted(pickle.load(open(RAW / "days.pkl", "rb")), key=lambda r: (T.SYMBOLS.index(r["symbol"]), r["day"]))
    hz = pickle.load(open(RAW / "horizons.pkl", "rb"))
    qa = {s: RV.parent_qty([r["segs"]["A"] for r in days if r["symbol"] == s]) for s in T.SYMBOLS}
    path = RAW / "followup_cf.pkl"
    if path.exists():
        cf = pickle.load(open(path, "rb"))
    else:
        cf = pool_map(cf_job, [(r["symbol"], r["day"], qa[r["symbol"]]) for r in days], procs, "C-filtered")
        pickle.dump(cf, open(path, "wb"))
    pd.DataFrame([d for x in cf for d in x["drops"]]).to_csv(OUT / "followup_dropped.csv", index=False)
    allh = hz + [{k: v for k, v in x.items() if k != "drops"} for x in cf]

    rows = []
    rng = np.random.default_rng(SEED)
    for s in T.SYMBOLS:
        for h in T.HORIZONS:
            seg = {v: [x[h] for x in sorted([x for x in allh if x["symbol"] == s and x["variant"] == v], key=lambda x: x["day"])] for v in VARIANTS}
            n = len(seg["A"])
            assert all(len(v) == n for v in seg.values())
            sums = {v: np.array([x["sums"] for x in seg[v]]) for v in VARIANTS}
            gs = {(v, lot): (np.array([x[f"gap_{lot}"].sum() for x in seg[v]]), np.array([len(x[f"gap_{lot}"]) for x in seg[v]], float))
                  for v in VARIANTS for lot in T.LOTS}
            draws = {(k, st, lot): [] for k in VARIANTS + [f"{a}-{b}" for a, b in DIFFS] for st in ("S3", "S4") for lot in T.LOTS}
            for _ in range(T.N_BOOT):
                pick = rng.choice(np.arange(n), n)
                val = {}
                for v in VARIANTS:
                    s3 = T._slope(sums[v][pick].sum(0))
                    for lot in T.LOTS:
                        g, c = gs[(v, lot)]
                        val[(v, lot)] = (s3, g[pick].sum() / c[pick].sum())
                for lot in T.LOTS:
                    for v in VARIANTS:
                        draws[(v, "S3", lot)].append(val[(v, lot)][0])
                        draws[(v, "S4", lot)].append(val[(v, lot)][1])
                    for a, b in DIFFS:
                        draws[(f"{a}-{b}", "S3", lot)].append(val[(a, lot)][0] - val[(b, lot)][0])
                        draws[(f"{a}-{b}", "S4", lot)].append(val[(a, lot)][1] - val[(b, lot)][1])
            pt = {(v, lot): stats(seg[v], lot) for v in VARIANTS for lot in T.LOTS}
            for a, b in DIFFS:
                for lot in T.LOTS:
                    pt[(f"{a}-{b}", lot)] = (pt[(a, lot)][0] - pt[(b, lot)][0], pt[(a, lot)][1] - pt[(b, lot)][1])
            for k in VARIANTS + [f"{a}-{b}" for a, b in DIFFS]:
                for lot in T.LOTS:
                    for i, st in enumerate(("S3", "S4")):
                        if st == "S3" and lot != 100:
                            continue  # S3 does not depend on the lot
                        lo, hi = _ci(draws[(k, st, lot)])
                        bound = T.BOUND_S3 if st == "S3" else T.BOUND_S4
                        rows.append({"symbol": s, "horizon_s": h, "variant": k, "kind": "difference" if "-" in k else "variant", "statistic": st,
                                     "lot": lot if st == "S4" else None, "estimate": pt[(k, lot)][i], "lo": lo, "hi": hi,
                                     "excludes_zero": bool(lo > 0 or hi < 0), "within_bound": bool(-bound <= lo and hi <= bound) if "-" in k else None})
    res = pd.DataFrame(rows)
    # consistency with the committed check at 30 s (same summaries, same functions)
    summ = pd.read_csv(OUT / "summary.csv", float_precision="round_trip")
    for s in T.SYMBOLS:
        for v in ("A", "C", "D"):
            r = summ[(summ["symbol"] == s) & (summ["variant"] == v)].iloc[0]
            e = res[(res["symbol"] == s) & (res["horizon_s"] == 30) & (res["variant"] == v)]
            assert np.isclose(e[e["statistic"] == "S3"]["estimate"].iloc[0], r["S3_slope"], rtol=0, atol=1e-12)
            assert np.isclose(e[(e["statistic"] == "S4") & (e["lot"] == 100)]["estimate"].iloc[0], r["S4"], rtol=0, atol=1e-12)
    res.to_csv(OUT / "followup_horizons.csv", index=False)
    print("followup_horizons.csv written")

    ag = pool_map(aggregates_job, [(r["symbol"], r["day"]) for r in days], 1, "aggregates")  # one process: timings are per core
    # the local aggregates agree with the inputs of variant C
    for a in ag:
        r = next(x for x in days if x["symbol"] == a["symbol"] and x["day"] == a["day"])
        bid, ask, trc = r["inputs"]["C"]
        v30, s30 = RV.bin_flows(trc, 720, 30.0)
        assert np.array_equal(v30, a["bins"]["vol30"]) and np.array_equal(s30, a["bins"]["sv30"])
        assert np.array_equal(0.5 * (bid + ask), a["bins"]["mid5"], equal_nan=True)
    pickle.dump(ag, open(RAW / "followup_aggregates.pkl", "wb"))
    pd.DataFrame([{k: v for k, v in a.items() if k != "bins"} for a in ag]).to_csv(OUT / "followup_scale_local.csv", index=False)
    print("followup_scale_local.csv written")


if __name__ == "__main__":
    run(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
