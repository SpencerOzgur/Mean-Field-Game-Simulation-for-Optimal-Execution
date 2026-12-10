"""
Validation of simrel/experiments/taq_xsec_analysis.py without touching cross-section outcomes.

    python simrel/experiments/taq_xsec_analysis.py reproduce [procs]
        The 24 already-analysed INTC/CSCO/MSFT stock-days of the TAQ check (data/taq/): their raw trades and NBBO are
        binned locally into the pull's file format (C-filtered and D, with taq_check.lee_ready and taq_followup.regular,
        as in taq_xsec_pull.check_local), run through the analysis code, and compared with the committed C-filtered
        (and D) point estimates of results/simrel/goal2/taq_check/followup_horizons.csv (taq_check.md section 8) at
        5 to 120 s, S3 slope and S4 at lot 1 (and lot 100 is not part of the plan). C-filtered uses A's Q, as there.
        The three stock-days also pulled by the extended server query (data/taq_xsec/check/) are compared bin by bin.

    python simrel/experiments/taq_xsec_analysis.py synthetic [procs]
        Fake stock-days in the same file format with planted properties (persistent signs, impact), data-rule cases and
        known shares; the full analyze() is run on them and the recovered values are compared with the planted ones.

Writes only to the scratch folder given by TAQ_XSEC_SCRATCH (default: /private/tmp/taq_xsec_validate) and prints a
summary; nothing under data/taq_xsec/days is read.
"""

from __future__ import annotations

import os
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from simrel.experiments import taq_xsec_analysis as A  # noqa: E402
from simrel.metrics import reversal as RV  # noqa: E402

SCRATCH = Path(os.environ.get("TAQ_XSEC_SCRATCH", "/private/tmp/taq_xsec_validate"))
COLS = ["i", "qb", "qa", "bad"] + [f"{m}_{v}" for v in "cfd" for m in ("n", "sh", "vs", "sv")] + [f"dv_{v}" for v in "cfd"]


# ====================================================================== reproduction on the TAQ check
def build_day(sym: str, day: str) -> pd.DataFrame:
    """The pull's 5 s file for one TAQ-check stock-day, from the raw parquet (the local half of the pull check)."""
    from simrel.experiments import taq_check as T
    from simrel.experiments import taq_followup as F
    taq = T.load_taq(sym, day)
    tr, q = taq["trades"], taq["nbbo"]
    sign, _ = T.lee_ready(tr, q)
    t_ns, size = tr["t_ns"].to_numpy(np.int64), tr["size"].to_numpy(np.int64)
    price = tr["price"].to_numpy(float)
    seg = (t_ns >= T.T0) & (t_ns < T.T1)
    j = (t_ns - T.T0) // (5 * 10**9)
    masks = {"c": np.ones(len(tr), bool), "f": ~(tr["ex"] == "D").fillna(False).to_numpy(bool) & F.regular(tr["tr_scond"]),
             "d": tr["ex"].isin(["Q", "T"]).to_numpy(bool)}
    out = {"i": np.arange(A.N_GRID)}
    bid, ask = T.nbbo_grid(q)
    out["qb"], out["qa"] = bid / 1e4, ask / 1e4
    nb = pd.read_parquet(T.TAQ / f"{sym}_{day}_nbbo.parquet")
    nb = nb[nb["sym_suffix"].isna()].sort_values("t_ns", kind="stable")
    okq = ((nb["best_bid"] > 0) & (nb["best_ask"] > nb["best_bid"])).fillna(False).to_numpy(bool)
    g = T.T0 + np.arange(A.N_GRID) * 5 * 10**9
    idx = np.searchsorted(nb["t_ns"].to_numpy(np.int64), g, side="right") - 1
    out["bad"] = np.where(idx >= 0, ~okq[np.clip(idx, 0, None)], True)
    for v, m in masks.items():
        k = seg & m
        for name, val in (("n", np.ones(len(tr))), ("sh", size), ("vs", size * np.abs(sign)), ("sv", size * sign)):
            arr = np.zeros(A.N_GRID)
            np.add.at(arr, j[k], val[k])
            out[f"{name}_{v}"] = arr.astype(np.int64)
        dv = np.zeros(A.N_GRID)
        np.add.at(dv, j[k], (price * size)[k])
        out[f"dv_{v}"] = dv
    return pd.DataFrame(out)[COLS]


def reproduce(procs: int) -> int:
    from simrel.experiments import taq_check as T
    warnings.filterwarnings("ignore")
    d = SCRATCH / "reproduce" / "days"
    d.mkdir(parents=True, exist_ok=True)
    perm = {"INTC": 1, "CSCO": 2, "MSFT": 3}
    days = sorted(pickle.load(open(T.RAW / "days.pkl", "rb")), key=lambda r: (T.SYMBOLS.index(r["symbol"]), r["day"]))
    qa = {s: RV.parent_qty([r["segs"]["A"] for r in days if r["symbol"] == s]) for s in T.SYMBOLS}
    qd = {s: RV.parent_qty([r["segs"]["D"] for r in days if r["symbol"] == s]) for s in T.SYMBOLS}
    print("A's Q:", qa, " D's Q (TAQ check):", qd)
    for r in days:
        f = d / f"{perm[r['symbol']]}_{r['day'].replace('-', '')}.parquet"
        if not f.exists():
            build_day(r["symbol"], r["day"]).to_parquet(f, index=False)
    # bins against the extended server query (taq_xsec_pull check), where available
    srv = []
    for f in sorted((ROOT / "data" / "taq_xsec" / "check").glob("*.parquet")):
        sym, day = f.stem.split("_")
        a = A.read_day(f)
        b = A.read_day(d / f"{perm[sym]}_{day.replace('-', '')}.parquet")
        eq = all(np.array_equal(a[c].to_numpy(float), b[c].to_numpy(float), equal_nan=True) for c in COLS if not c.startswith("dv_"))
        eq &= all(np.allclose(a[c].to_numpy(float), b[c].to_numpy(float), rtol=1e-12, atol=1e-6) for c in COLS if c.startswith("dv_"))
        srv.append((sym, day, eq))
        print(f"server-side file {sym} {day} equal to the local build: {eq} (exact in {len(COLS) - 3} columns; dollar volume "
              f"to rtol 1e-12, as taq_xsec_pull.check_local: server numeric vs local float summation order)")
    ref = pd.read_csv(T.OUT / "followup_horizons.csv", float_precision="round_trip")
    rows = []
    for s in T.SYMBOLS:
        dl = [{"day": r["day"], "status": "file", "path": str(d / f"{perm[s]}_{r['day'].replace('-', '')}.parquet")} for r in days if r["symbol"] == s]
        out = A.stock_job((perm[s], dl, {"min_days": 1, "qty": {"C-filtered": qa[s], "D": qd[s]}}))
        for vname, code in (("C-filtered", "Cf"), ("D", "D")):
            rec = out["variants"][vname]
            assert rec["n_valid"] == 8, (s, vname, rec["n_valid"], rec["drops"])
            for h in A.HORIZONS:
                e3 = ref[(ref["symbol"] == s) & (ref["horizon_s"] == h) & (ref["variant"] == code) & (ref["statistic"] == "S3")]["estimate"].iloc[0]
                e4 = ref[(ref["symbol"] == s) & (ref["horizon_s"] == h) & (ref["variant"] == code) & (ref["statistic"] == "S4") & (ref["lot"] == 1)]["estimate"].iloc[0]
                rows.append({"symbol": s, "variant": vname, "horizon_s": h, "S3_committed": e3, "S3_here": rec["stats"][f"S3_{h}_bp"],
                             "S4_lot1_committed": e4, "S4_lot1_here": rec["stats"][f"S4_{h}_bp"]})
    res = pd.DataFrame(rows)
    res["S3_absdiff"] = (res["S3_here"] - res["S3_committed"]).abs()
    res["S4_absdiff"] = (res["S4_lot1_here"] - res["S4_lot1_committed"]).abs()
    res.to_csv(SCRATCH / "reproduce" / "reproduce.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.to_string(index=False))
    tol = 1e-9
    ok = bool((res["S3_absdiff"] < tol).all() and (res["S4_absdiff"] < tol).all() and all(e for _, _, e in srv))
    print(f"max |diff| S3 {res['S3_absdiff'].max():.3g}, S4 {res['S4_absdiff'].max():.3g} (tolerance {tol}); "
          f"Q of D here = TAQ check's: {qd}. REPRODUCTION {'PASSED' if ok else 'FAILED'}")
    return 0 if ok else 1


# ====================================================================== synthetic planted check
def fake_day(rng, kind: dict, n_trades_scale: float = 1.0, bad_share: float = 0.0) -> pd.DataFrame:
    """One fake stock-day. Every bin has trades on its main side; eps_t is a Markov chain with persistence p
    (P(eps_t = eps_{t-1}) = p); the mid moves one tick in the direction of eps_t during bin t with probability pi,
    plus an independent +-1 tick with probability rho / 2 each. Known: C(l) = (2p - 1)^l, R(l) = pi sum_{k<l} (2p-1)^k."""
    p, pi, rho, spread, px = kind["p"], kind["pi"], kind["rho"], kind["spread"], kind["price"]
    nb = A.N_BIN5
    flip = rng.random(nb) > p
    eps = np.empty(nb)
    e = 1.0 if rng.random() < 0.5 else -1.0
    for t in range(nb):
        if t and flip[t]:
            e = -e
        eps[t] = e
    move = eps * (rng.random(nb) < pi) + np.where(rng.random(nb) < rho, np.where(rng.random(nb) < 0.5, 1.0, -1.0), 0.0)
    bid_t = np.r_[0.0, np.cumsum(move)] + round(px * 100)  # bid in ticks at each grid point
    qb = bid_t / 100.0
    qa = (bid_t + spread) / 100.0
    opp = 100 * rng.poisson(0.5, nb)
    main = opp + 100 * (1 + rng.poisson(2.0, nb))
    n = np.maximum(1, rng.poisson(3.0 * n_trades_scale, nb))
    if n_trades_scale < 1:  # a thin day: most bins without trades
        has = rng.random(nb) < 0.005
        n, main, opp = np.where(has, n, 0), np.where(has, main, 0), np.where(has, opp, 0)
    vs = main + opp
    sv = (eps * (main - opp)).astype(np.int64)
    mid = (qb + qa) / 2
    out = {"i": np.arange(A.N_GRID), "qb": qb, "qa": qa, "bad": rng.random(A.N_GRID) < bad_share}
    for v, scale in (("c", 1), ("f", 1), ("d", 2)):
        out[f"n_{v}"] = np.r_[n // scale, 0]
        out[f"sh_{v}"] = np.r_[vs // scale, 0]
        out[f"vs_{v}"] = np.r_[vs // scale, 0]
        out[f"sv_{v}"] = np.r_[sv // scale, 0]
        out[f"dv_{v}"] = np.r_[(vs // scale) * mid[:-1], 0.0]
    df = pd.DataFrame(out)[COLS]
    return df


def synthetic(procs: int) -> int:
    warnings.filterwarnings("ignore")
    root = SCRATCH / "synthetic"
    dd = root / "days"
    dd.mkdir(parents=True, exist_ok=True)
    days = pd.read_csv(ROOT / "data" / "taq_xsec" / "trade_days.csv")["day"].astype(str).tolist()[:110]  # dates only
    kinds = {"cont": dict(p=0.97, pi=0.3, rho=0.2, spread=1, price=25.0),  # persistent flow with impact: continuation
             "persist": dict(p=0.97, pi=0.0, rho=0.2, spread=1, price=25.0),  # persistent flow, no impact
             "null": dict(p=0.5, pi=0.0, rho=0.2, spread=1, price=25.0)}
    stocks = []
    for dec in range(1, 11):
        for k in range(4):
            permno = 100 * dec + k
            kind = "cont" if dec <= 2 else ("persist" if dec == 3 else "null")
            stocks.append({"permno": permno, "decile": dec, "ticker": f"S{permno}", "mcap": 1e5 * dec * (1 + k), "linked": True, "kind": kind})
    stocks.append({"permno": 1199, "decile": 10, "ticker": "UNL", "mcap": 1e6, "linked": False, "kind": "null"})
    sample = pd.DataFrame(stocks)
    thin_stock, bad_stock = 1001, 902  # thin: 20 thin days -> 90 valid -> dropped; bad: 3 days with 10% invalid quotes
    unlinked = {(503, days[5]), (503, days[6])}
    failed = {(703, days[10]): "synthetic permanent failure"}
    design = {"fewer than 50 trades": 20, "invalid NBBO at more than 5% of grid points": 3, "no link": 2, "pull failed after all retries": 1}
    rng0 = np.random.default_rng(12345)
    for s in stocks:
        if not s["linked"]:
            continue
        for i, day in enumerate(days):
            key = (s["permno"], day)
            if key in unlinked or key in failed:
                continue
            f = dd / f"{s['permno']}_{day.replace('-', '')}.parquet"
            if f.exists():
                continue
            rng = np.random.default_rng([s["permno"], i, 7])
            fake_day(rng, kinds[s["kind"]], n_trades_scale=0.1 if (s["permno"] == thin_stock and i < 20) else 1.0,
                     bad_share=0.10 if (s["permno"] == bad_stock and i < 3) else 0.0).to_parquet(f, index=False)
    fams = {(f, h): v for f, v in zip(A.FAMILIES, (-0.1887, -0.1376, -0.0326)) for h in A.HORIZONS}
    cfg = {"days_dir": dd, "sample": sample[["permno", "decile", "ticker", "mcap", "linked"]], "trade_days": days, "unlinked": unlinked,
           "failed": failed, "failed_detail": failed, "out_dir": root / "out", "report": root / "out" / "report.md", "figures": True,
           "procs": procs, "families": fams, "sim": True, "stockday_out": None}
    T = A.analyze(cfg)
    st = T["stocks"].merge(sample[["permno", "kind"]], on="permno")
    ok = True
    lines = []

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        lines.append(f"{'PASS' if cond else 'FAIL'}  {name} {detail}")

    # data rules
    dd_ = T["drops_days"]
    for vname in A.VARIANTS:
        for reason, n in design.items():
            got = int(dd_[(dd_["variant"] == vname) & (dd_["reason"] == reason)]["stock_days"].sum())
            check(f"drops {vname}: {reason}", got == n, f"(planted {n}, found {got})")
    ds = T["drops_stocks"]
    for vname in A.VARIANTS:
        got = set(T["stocks"][(T["stocks"]["variant"] == vname) & ~T["stocks"]["retained"]]["permno"])
        check(f"stock drop {vname}: thin stock dropped (<100 valid days)", got == {thin_stock}, f"(dropped {sorted(got)})")
        check(f"stock drop {vname}: unlinked stock recorded", int(ds[(ds["variant"] == vname) & (ds["reason"] == "no TAQ link in 2019")]["stocks"].sum()) == 1)
    # planted persistence and response (addendum)
    ad = T["add"].merge(sample[["permno", "kind"]], on="permno")
    a = ad[ad["variant"] == "C-filtered"]
    for kind, kd in kinds.items():
        x = a[a["kind"] == kind]
        r = 2 * kd["p"] - 1
        for l in A.LAGS5:
            c_true, r_true = r ** l, kd["pi"] * sum(r ** k for k in range(l))
            c_est, r_est = x[f"C{l}_5s"].mean(), x[f"R{l}_5s"].mean()
            cover = ((x[f"R{l}_5s_lo"] <= r_true) & (r_true <= x[f"R{l}_5s_hi"])).mean()
            check(f"addendum {kind}: C({l}) mean {c_est:.4f} vs planted {c_true:.4f}", abs(c_est - c_true) < 0.02)
            check(f"addendum {kind}: R({l}) mean {r_est:.4f} vs planted {r_true:.4f} (interval coverage {cover:.2f})", abs(r_est - r_true) < 0.03 + 0.03 * abs(r_true))
        if kind == "cont":
            rt = sum(r ** k for k in range(20))
            check(f"addendum cont: R20/R1 median {x['R20_R1_5s'].median():.3f} vs planted {rt:.3f}", abs(x["R20_R1_5s"].median() - rt) / rt < 0.05)
    # planted continuation: S3 > 0 and S4 < 0 for cont; null and persist ~ 0
    s = st[(st["variant"] == "C-filtered") & st["retained"]]
    c, n0, pe = s[s["kind"] == "cont"], s[s["kind"] == "null"], s[s["kind"] == "persist"]
    check("planted: S3 30 s > 0 in every continuation stock", (c["S3_30_t_lo"] > 0).all(), f"(S3 ticks {c['S3_30_t'].round(3).tolist()})")
    check("planted: S4 30 s interval < 0 in every continuation stock", (c["S4_30_t_hi"] < 0).all(), f"(S4 ticks {c['S4_30_t'].round(3).tolist()})")
    cov_null = ((n0["S4_30_t_lo"] <= 0) & (0 <= n0["S4_30_t_hi"])).mean()
    cov_pers = ((pe["S4_30_t_lo"] <= 0) & (0 <= pe["S4_30_t_hi"])).mean()
    check("null stocks: S4 30 s interval covers 0 in >= 85%", cov_null >= 0.85, f"({cov_null:.2f} of {len(n0)})")
    check("persistent-flow, no-impact stocks: S4 30 s interval covers 0", cov_pers >= 0.75, f"({cov_pers:.2f} of {len(pe)}; S4 {pe['S4_30_t'].round(3).tolist()})")
    # primary shares: classification against planted truth
    prim = T["primary"]
    for f, pt in zip(A.FAMILIES, (-0.1887, -0.1376, -0.0326)):
        row = prim[(prim["variant"] == "C-filtered") & (prim["family"] == f) & (prim["group"] == "all")].iloc[0]
        direct = int((s["S4_30_t_hi"] <= pt).sum())
        planted_below = int((c["S4_30_t_hi"] <= pt).sum())
        others_below = int(((s["kind"] != "cont") & (s["S4_30_t_hi"] <= pt)).sum())
        check(f"primary {f}: k = direct count of retained stocks with hi <= point", row["k"] == direct and row["n_stocks"] == len(s), f"(k {row['k']}/{row['n_stocks']})")
        check(f"primary {f}: classified stocks are the planted ones", others_below == 0, f"(planted classified {planted_below}/{len(c)}, others {others_below})")
        for d in range(1, 11):
            rd = prim[(prim["variant"] == "C-filtered") & (prim["family"] == f) & (prim["group"] == f"decile {d}")].iloc[0]
            sd = s[s["decile"] == d]
            check(f"primary {f} decile {d}: k and n", rd["k"] == int((sd["S4_30_t_hi"] <= pt).sum()) and rd["n_stocks"] == len(sd))
    # BH: planted flagged, null rarely
    fl = st[(st["variant"] == "C-filtered") & st["bh_flag"]]
    check("BH: every continuation stock flagged", set(c["permno"]) <= set(fl["permno"]), f"(flagged {sorted(fl['permno'])})")
    check("BH: at most one non-continuation stock flagged", int((fl["kind"] != "cont").sum()) <= 1)
    # unit checks: Wilson, BH, two-way clustered OLS
    lo, hi = A.wilson(8, 40)
    check("Wilson 8/40 = [0.1050, 0.3476]", abs(lo - 0.10496) < 1e-4 and abs(hi - 0.34755) < 1e-4, f"({lo:.5f}, {hi:.5f})")
    check("BH on a known vector", list(A.bh(np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]), 0.05)) == [True, True] + [False] * 8)
    rng = np.random.default_rng(1)
    bs, ses = [], []
    for _ in range(300):
        G1, G2 = 40, 50
        a1, a2 = rng.normal(size=G1), rng.normal(size=G2)
        g1, g2 = np.repeat(np.arange(G1), G2), np.tile(np.arange(G2), G1)
        b1, b2 = rng.normal(size=G1), rng.normal(size=G2)  # error cluster effects, independent of x
        x = rng.normal(size=G1 * G2) + a1[g1] + a2[g2]
        y = 1 + 2 * x + b1[g1] + b2[g2] + rng.normal(size=G1 * G2)
        o = A.ols_2way(y, np.c_[np.ones(len(x)), x], g1, g2)
        bs.append(o["b"][1])
        ses.append(o["se"][1])
    ratio = np.mean(ses) / np.std(bs)
    check(f"two-way clustered OLS: slope mean {np.mean(bs):.3f} (true 2), mean SE / SD of estimates {ratio:.2f}", abs(np.mean(bs) - 2) < 0.05 and 0.8 < ratio < 1.25)
    # simulated families computed
    check("addendum: simulated family 30 s values computed (all 480 episodes in the within-window version)",
          len(T["add_families"]) == 3 and int(T["add_families"]["episodes_30sw"].sum()) == 480,
          f"(episodes {T['add_families']['episodes_30sw'].tolist()}, complete {T['add_sim_info']['complete_episodes']})")
    # within-window real statistics recover the planted values too (30 s bins of a 5 s Markov chain)
    for kind, kd in kinds.items():
        x = a[a["kind"] == kind]
        r6 = (2 * kd["p"] - 1)
        for l in A.LAGS30:
            e_all, e_w = x[f"C{l}_30s"].mean(), x[f"C{l}_30sw"].mean()
            check(f"addendum {kind}: 30 s C({l}) all-pairs {e_all:.4f} vs within-window {e_w:.4f}", abs(e_all - e_w) < 0.03)
            r_all, r_w = x[f"R{l}_30s"].mean(), x[f"R{l}_30sw"].mean()
            check(f"addendum {kind}: 30 s R({l}) all-pairs {r_all:.4f} vs within-window {r_w:.4f}", abs(r_all - r_w) < 0.05 + 0.03 * abs(r_all))
    (root / "synthetic_checks.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"SYNTHETIC CHECK {'PASSED' if ok else 'FAILED'} ({sum(l.startswith('PASS') for l in lines)}/{len(lines)} checks)")
    return 0 if ok else 1
