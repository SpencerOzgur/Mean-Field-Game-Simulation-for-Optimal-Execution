"""Exploratory follow-up after the single pre-registered TAQ cross-section run (2026-12-10). POST HOC.

Reads only the committed outputs in results/simrel/goal2/taq_xsec/, the per-stock-day files already on disk
(data/taq_xsec/analysis_stockdays.parquet and data/taq_xsec/days/), and the simulated episodes the run used. Writes
results/simrel/goal2/taq_xsec_exploratory/ and simrel/reports/taq_xsec_exploratory.md. Changes no committed result.

Every quantity is reconciled with the committed run where one exists (asserts below): S4 in bp and its interval,
the tick regressions, the families' persistence values.

Usage: python -m simrel.experiments.taq_xsec_exploratory [procs]
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from simrel.experiments import taq_xsec_analysis as A  # noqa: E402
from simrel.metrics import reversal as RV  # noqa: E402

RUN = A.OUT
import os  # noqa: E402
SMOKE = os.environ.get("XSEC_SMOKE")  # scratch dir: write there and use 6 stocks for time of day (test only)
OUT = Path(SMOKE) if SMOKE else ROOT / "results" / "simrel" / "goal2" / "taq_xsec_exploratory"
REPORT = (Path(SMOKE) / "report.md") if SMOKE else ROOT / "simrel" / "reports" / "taq_xsec_exploratory.md"
STOCKDAYS = A.DATA / "analysis_stockdays.parquet"
FAMILIES = A.FAMILIES
# the values named in the request: S4 (bp) at 30 s from reversal_check.md, which is the lot-100 backtest
FAM_BP_REQ = {"agent-mix": -1.98, "latent": -1.41, "queue-reactive": -0.36}
TICK_GROUPS = [("tick_bp < 1", 0.0, 1.0), ("1 <= tick_bp < 3", 1.0, 3.0), ("3 <= tick_bp < 10", 3.0, 10.0), ("tick_bp >= 10", 10.0, np.inf)]
OPEN_WINDOWS = 3  # windows 0, 1, 2 of the 600 s grid from 09:45: 09:45 to 10:15
STATS = ["n", "mean", "sd", "min", "p5", "p25", "median", "p75", "p95", "max"]


def family_bp_lot1() -> dict:
    h = pd.read_csv(A.HORIZONS_CSV, float_precision="round_trip")
    h = h[(h["side"] == "simulated") & (h["horizon_s"] == A.H0)]
    return {r.unit: float(r.S4_lot1_both) for r in h.itertuples()}


def dist(x) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0, **{k: np.nan for k in STATS[1:]}}
    q = np.percentile(x, [5, 25, 50, 75, 95])
    return {"n": len(x), "mean": x.mean(), "sd": x.std(ddof=1) if len(x) > 1 else np.nan, "min": x.min(), "p5": q[0], "p25": q[1],
            "median": q[2], "p75": q[3], "p95": q[4], "max": x.max()}


def tick_group(t: float) -> str:
    for name, lo, hi in TICK_GROUPS:
        if lo <= t < hi:
            return name
    return "NaN"


def groups(s: pd.DataFrame, by_tick: bool = True):
    yield "all", s
    for d in range(1, 11):
        yield f"decile {d}", s[s["decile"] == d]
    if by_tick:
        for name, _, _ in TICK_GROUPS:
            yield name, s[s["tick_group"] == name]


def shares(s: pd.DataFrame, hi_col: str, fam: dict, label: str, extra: dict) -> list:
    out = []
    for f in FAMILIES:
        pt = fam[f]
        for grp, sub in groups(s):
            hi = sub[hi_col].to_numpy(float)
            k = int((hi <= pt).sum())
            lo_w, hi_w = A.wilson(k, len(sub))
            out.append({**extra, "family_values": label, "family": f, "family_bp": pt, "group": grp, "n_stocks": len(sub), "k": k,
                        "share": k / len(sub) if len(sub) else np.nan, "wilson_lo": lo_w, "wilson_hi": hi_w,
                        "n_interval_nan": int((~np.isfinite(hi)).sum())})
    return out


# ---------------------------------------------------------------- item 4: per-window gaps by part of the day
def tod_job(args) -> tuple[int, dict]:
    warnings.filterwarnings("ignore")
    permno, days, qty = args
    for d in days:
        if d["status"] == "file":
            d["df"] = A.read_day(Path(d["path"]))
    out = {}
    for vname, v in A.VARIANTS.items():
        if vname not in qty:
            continue
        valid, _ = A.day_status(days, v)
        rows = []
        for day, inp in valid:
            seg = RV.segment_summary(inp["bid"], inp["ask"], inp["trades"], A.TICK_U, bin_s=float(A.H0))
            wi = A.window_index(inp["bid"], inp["ask"], float(A.H0))
            assert len(wi) == len(seg["windows"])
            g = np.array([(lambda r: r["p6"] - r["twap"])(RV.backtest(w["mid"], w["vol"], w["signed"], qty[vname], "sell", False, w["bid"], w["ask"], lot=1))
                          for w in seg["windows"]], float)
            op = wi < OPEN_WINDOWS
            rows.append({"day": day, "g_open": float(g[op].sum()), "n_open": int(op.sum()), "g_rest": float(g[~op].sum()), "n_rest": int((~op).sum())})
        out[vname] = pd.DataFrame(rows)
    return permno, out


def tod_compute(stocks: pd.DataFrame, procs: int) -> pd.DataFrame:
    cfg = A.real_cfg(procs)
    sample = cfg["sample"]
    keep = stocks[stocks["retained"]]
    jobs = []
    for r in sample[sample["linked"]].itertuples():
        q = {v: int(x) for v, x in keep[keep["permno"] == r.permno][["variant", "qty"]].itertuples(index=False)}
        if not q:
            continue
        dl = []
        for day in cfg["trade_days"]:
            key = (int(r.permno), day)
            if key in cfg["unlinked"]:
                dl.append({"day": day, "status": A.REASONS[0]})
            elif key in cfg["failed"]:
                dl.append({"day": day, "status": A.REASONS[1]})
            else:
                dl.append({"day": day, "status": "file", "path": str(A.DAYS_DIR / f"{r.permno}_{day.replace('-', '')}.parquet")})
        jobs.append((int(r.permno), dl, q))
    if SMOKE:
        jobs = jobs[:6]
    t0 = time.time()
    res = []
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(procs) as pool:
        for i, r in enumerate(pool.imap_unordered(tod_job, jobs, chunksize=1)):
            res.append(r)
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                print(f"{time.strftime('%H:%M:%S')} time of day {i + 1}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    rows = []
    for permno, out in res:
        for vname, df in out.items():
            rows.append(df.assign(permno=permno, variant=vname))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- item 6: family draws
def family_draw_counts():
    """Re-run the committed sim_persistence with the same seeds, recording the finite draws behind every interval."""
    calls = []
    orig = A.pct

    def rec(v):
        v = np.asarray(v, float)
        calls.append(int(np.isfinite(v).sum()))
        return orig(v)

    A.pct = rec
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            fam, info = A.sim_persistence()
    finally:
        A.pct = orig
    names = []
    for f in FAMILIES:
        for suf in ("_30sw", "_30s"):
            for stat in ("C", "R"):
                for l in A.LAGS30:
                    names.append((f, suf, f"{stat}{l}"))
            names.append((f, suf, "R10_R1"))
    assert len(names) == len(calls), (len(names), len(calls))
    cnt = pd.DataFrame([{"family": f, "version": suf, "stat": s, "valid_draws": c} for (f, suf, s), c in zip(names, calls)])
    return fam, cnt


# ---------------------------------------------------------------- formatting
def fmt(x, d: int = 4) -> str:
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}"
    if x is None or not np.isfinite(x):
        return "NaN"
    if abs(x) < 1e-12:
        return "0"
    if abs(x) >= 1e4 or abs(x) < 1e-3:
        return f"{x:.4g}"
    return f"{x:.{d}f}"


def table(df: pd.DataFrame, cols: list, heads: list | None = None) -> str:
    heads = heads or cols
    out = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(cols)]
    for r in df[cols].itertuples(index=False):
        out.append("| " + " | ".join(fmt(v) if isinstance(v, (float, int, np.floating, np.integer)) and not isinstance(v, bool) else str(v) for v in r) + " |")
    return "\n".join(out)


def share_cell(r) -> str:
    return f"{fmt(r.share)} [{fmt(r.wilson_lo)}, {fmt(r.wilson_hi)}] ({r.k}/{r.n_stocks})"


def share_grid(sh: pd.DataFrame, variant: str, label: str) -> str:
    x = sh[(sh["variant"] == variant) & (sh["family_values"] == label)]
    out = ["| group | stocks | " + " | ".join(f"{f} ({fmt(x[x['family'] == f]['family_bp'].iloc[0], 3)} bp)" for f in FAMILIES) + " |",
           "|" + "---|" * (2 + len(FAMILIES))]
    for grp in x["group"].unique():
        g = x[x["group"] == grp]
        out.append(f"| {grp} | {int(g['n_stocks'].iloc[0])} | " + " | ".join(share_cell(g[g["family"] == f].iloc[0]) for f in FAMILIES) + " |")
    return "\n".join(out)


# ---------------------------------------------------------------- main
def main(procs: int) -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    stocks = pd.read_csv(RUN / "stocks.csv", float_precision="round_trip")
    st = stocks[stocks["retained"]].copy()
    st["tick_group"] = st["tick_bp"].map(tick_group)
    sd = pd.read_parquet(STOCKDAYS)
    fam_req, fam_l1 = FAM_BP_REQ, family_bp_lot1()
    checks = []

    # ---- reconcile the committed bp S4 at 30 s with the day-level values (window gap in ticks x the day's tick in bp)
    sd["g_bp"] = sd["S4_30_t"] * sd["tick_bp"] * sd["n_windows"]
    sd["half_spread_bp"] = sd["spread_ticks"] * sd["tick_bp"] / 2.0
    rec = []
    max_dev = 0.0
    for (v, p), x in sd.groupby(["variant", "permno"], sort=False):
        x = x.sort_values("day")
        n = len(x)
        idx = A.boot_idx(p, n)
        g, w, hs = x["g_bp"].to_numpy(), x["n_windows"].to_numpy(float), x["half_spread_bp"].to_numpy()
        g = np.where(w > 0, g, 0.0)
        s4 = g.sum() / w.sum()
        lo, hi = A.pct(A.ratio_draws(g, w, idx))
        row = st[(st["variant"] == v) & (st["permno"] == p)].iloc[0]
        for a, b in ((s4, row["S4_30_bp"]), (lo, row["S4_30_bp_lo"]), (hi, row["S4_30_bp_hi"])):
            max_dev = max(max_dev, abs(a - b) / max(1.0, abs(b)))
        hs_mean = hs.mean()
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio_d = A.ratio_draws(g, w, idx) / hs[idx].mean(1)
        rlo, rhi = A.pct(ratio_d)
        rec.append({"variant": v, "permno": p, "n_days": n, "half_spread_bp_mean": hs_mean, "S4_30_over_half_spread": s4 / hs_mean,
                    "S4_30_over_half_spread_lo": rlo, "S4_30_over_half_spread_hi": rhi})
    assert max_dev < 1e-9, max_dev
    checks.append(f"S4 at 30 s in bp and its 95% interval, recomputed from the stock-day file as sum(S4_t x tick_bp x windows) / sum(windows) with the committed draws, match stocks.csv for all {len(rec)} stock-variants: largest relative difference {max_dev:.2e}.")
    st = st.merge(pd.DataFrame(rec), on=["variant", "permno"], how="left")

    # ---- item 1 and 3: distributions in bp and shares
    dist_rows = []
    for v in A.VARIANTS:
        s = st[st["variant"] == v]
        for subset, ss in (("all stocks", s), ("5 <= tick_bp <= 20", s[(s["tick_bp"] >= 5) & (s["tick_bp"] <= 20)])):
            for h in A.HORIZONS:
                for grp, sub in groups(ss):
                    dist_rows.append({"variant": v, "subset": subset, "horizon_s": h, "group": grp, **dist(sub[f"S4_{h}_bp"])})
    D1 = pd.DataFrame(dist_rows)
    D1.to_csv(OUT / "s4_bp_distribution.csv", index=False)
    sh_rows = []
    for v in A.VARIANTS:
        s = st[st["variant"] == v]
        for subset, ss in (("all stocks", s), ("5 <= tick_bp <= 20", s[(s["tick_bp"] >= 5) & (s["tick_bp"] <= 20)])):
            for label, fam in (("requested (reversal_check S4, lot 100)", fam_req), ("lot 1 (horizons.csv S4_lot1_both)", fam_l1)):
                sh_rows += shares(ss, "S4_30_bp_hi", fam, label, {"variant": v, "subset": subset})
    SH = pd.DataFrame(sh_rows)
    SH.to_csv(OUT / "s4_bp_shares.csv", index=False)

    # ---- item 2: S4 / mean half-spread
    hs_rows = []
    for v in A.VARIANTS:
        s = st[st["variant"] == v]
        for grp, sub in groups(s):
            hs_rows.append({"variant": v, "group": grp, "measure": "S4_30 / mean half-spread", **dist(sub["S4_30_over_half_spread"])})
            hs_rows.append({"variant": v, "group": grp, "measure": "mean half-spread (bp)", **dist(sub["half_spread_bp_mean"])})
    HS = pd.DataFrame(hs_rows)
    HS.to_csv(OUT / "s4_half_spread.csv", index=False)

    # ---- item 4: open (09:45 to 10:15) against the rest, bp
    tod = tod_compute(stocks, procs)
    if not SMOKE:
        tod.to_parquet(A.DATA / "exploratory_tod_stockdays.parquet", index=False)
    tod_rows, max_dev_t = [], 0.0
    for (v, p), x in tod.groupby(["variant", "permno"], sort=False):
        x = x.sort_values("day")
        idx = A.boot_idx(p, len(x))
        row = st[(st["variant"] == v) & (st["permno"] == p)].iloc[0]
        tot = (x["g_open"].sum() + x["g_rest"].sum()) / (x["n_open"].sum() + x["n_rest"].sum())
        max_dev_t = max(max_dev_t, abs(tot - row["S4_30_bp"]) / max(1.0, abs(row["S4_30_bp"])))
        r = {"variant": v, "permno": p, "decile": row["decile"], "tick_bp": row["tick_bp"], "n_days": len(x)}
        for part in ("open", "rest"):
            g, w = x[f"g_{part}"].to_numpy(), x[f"n_{part}"].to_numpy(float)
            r[f"S4_{part}_bp"] = g.sum() / w.sum() if w.sum() else np.nan
            r[f"S4_{part}_bp_lo"], r[f"S4_{part}_bp_hi"] = A.pct(A.ratio_draws(g, w, idx))
            r[f"n_windows_{part}"] = int(w.sum())
        tod_rows.append(r)
    st[["variant", "permno", "ticker", "decile", "tick_bp", "tick_group", "spread_ticks", "half_spread_bp_mean", "S4_30_bp", "S4_30_bp_lo",
        "S4_30_bp_hi", "S4_30_over_half_spread", "S4_30_over_half_spread_lo", "S4_30_over_half_spread_hi"]].to_csv(OUT / "stocks_bp.csv", index=False)
    assert max_dev_t < 1e-9, max_dev_t
    checks.append(f"Time of day: open plus rest windows, recomputed from the day files, reproduce the committed S4 at 30 s in bp for all {len(tod_rows)} stock-variants: largest relative difference {max_dev_t:.2e}.")
    TD = pd.DataFrame(tod_rows)
    TD.to_csv(OUT / "tod_stocks.csv", index=False)
    td_dist, td_sh = [], []
    for v in A.VARIANTS:
        s = TD[TD["variant"] == v]
        for part in ("open", "rest"):
            td_dist.append({"variant": v, "part": part, **dist(s[f"S4_{part}_bp"])})
            for label, fam in (("requested (reversal_check S4, lot 100)", fam_req), ("lot 1 (horizons.csv S4_lot1_both)", fam_l1)):
                for f in FAMILIES:
                    hi = s[f"S4_{part}_bp_hi"].to_numpy(float)
                    k = int((hi <= fam[f]).sum())
                    lo_w, hi_w = A.wilson(k, len(s))
                    td_sh.append({"variant": v, "part": part, "family_values": label, "family": f, "family_bp": fam[f], "n_stocks": len(s), "k": k,
                                  "share": k / len(s), "wilson_lo": lo_w, "wilson_hi": hi_w, "n_interval_nan": int((~np.isfinite(hi)).sum())})
    TDD, TDS = pd.DataFrame(td_dist), pd.DataFrame(td_sh)
    TDD.to_csv(OUT / "tod_distribution.csv", index=False)
    TDS.to_csv(OUT / "tod_shares.csv", index=False)

    # ---- item 5: regressions in bp beside the tick versions
    reg_c = pd.read_csv(RUN / "regressions.csv", float_precision="round_trip")
    names = ["const", "tick_bp", "spread_ticks", "log_dollar_volume", "rv_bp", "log_mcap"]
    regs, max_dev_r = [], 0.0
    for v in A.VARIANTS:
        x = sd[sd["variant"] == v].copy()
        with np.errstate(divide="ignore"):
            x["log_dollar_volume"] = np.log(x["dollar_volume"])
        x["S4_30_bp"] = x["S4_30_t"] * x["tick_bp"]
        x["S3_30_bp"] = x["S3_30_t"] * x["tick_bp"]
        for dep_t, dep_b in (("S4_30_t", "S4_30_bp"), ("S3_30_t", "S3_30_bp")):
            res = {}
            for dep in (dep_t, dep_b):
                z = x[np.isfinite(x[[dep] + names[1:]].to_numpy(float)).all(1)]
                X = np.c_[np.ones(len(z)), z[names[1:]].to_numpy(float)]
                res[dep] = (A.ols_2way(z[dep].to_numpy(float), X, z["permno"].to_numpy(), z["day"].to_numpy()), len(x) - len(z))
            o_t, o_b = res[dep_t][0], res[dep_b][0]
            c = reg_c[(reg_c["variant"] == v) & (reg_c["dependent"] == dep_t)].set_index("regressor")
            for i, nm in enumerate(names):
                max_dev_r = max(max_dev_r, abs(o_t["b"][i] - c.loc[nm, "coef"]) / max(1e-12, abs(c.loc[nm, "coef"])),
                                abs(o_t["se"][i] - c.loc[nm, "se_2way"]) / c.loc[nm, "se_2way"])
                sig_t, sig_b = abs(o_t["t"][i]) >= A.Z, abs(o_b["t"][i]) >= A.Z
                regs.append({"variant": v, "dependent": dep_t[:2] + "_30", "regressor": nm, "coef_ticks": o_t["b"][i], "se_ticks": o_t["se"][i],
                             "t_ticks": o_t["t"][i], "coef_bp": o_b["b"][i], "se_bp": o_b["se"][i], "t_bp": o_b["t"][i],
                             "sign_change": bool(np.sign(o_t["b"][i]) != np.sign(o_b["b"][i])),
                             "significance_change": "" if sig_t == sig_b else ("lost" if sig_t else "gained"),
                             "n_obs_ticks": o_t["n"], "n_obs_bp": o_b["n"], "r2_ticks": o_t["r2"], "r2_bp": o_b["r2"],
                             "eig_clipped_bp": o_b["eig_clipped"], "n_excluded_nonfinite_bp": res[dep_b][1]})
    assert max_dev_r < 1e-8, max_dev_r
    checks.append(f"Regressions in ticks, re-estimated from the stock-day file, reproduce regressions.csv (coefficients and two-way standard errors): largest relative difference {max_dev_r:.2e}.")
    RG = pd.DataFrame(regs)
    RG.to_csv(OUT / "regressions_bp.csv", index=False)

    # ---- item 6: families
    fam_tab, cnt = family_draw_counts()
    fc = pd.read_csv(RUN / "addendum1_families.csv", float_precision="round_trip")
    num = [c for c in fc.columns if c != "family"]
    assert np.allclose(fam_tab[num].to_numpy(float), fc[num].to_numpy(float), rtol=0, atol=0, equal_nan=True)
    checks.append("Family persistence values and intervals, re-run with the committed seeds, equal addendum1_families.csv exactly.")
    cnt.to_csv(OUT / "family_draw_counts.csv", index=False)
    fam_rows = []
    for r in fc.itertuples():
        for suf, label in (("_30sw", "within windows (addendum 2, primary)"), ("_30s", "across windows, complete episodes (sensitivity)")):
            c = cnt[(cnt["family"] == r.family) & (cnt["version"] == suf)].set_index("stat")["valid_draws"]
            g = lambda k: getattr(r, k.replace(" ", ""))  # noqa: E731
            fam_rows.append({"family": r.family, "version": label, "R1": g(f"R1{suf}"), "R1_lo": g(f"R1{suf}_lo"), "R1_hi": g(f"R1{suf}_hi"),
                             "R1_draws": int(c["R1"]), "R10": g(f"R10{suf}"), "R10_lo": g(f"R10{suf}_lo"), "R10_hi": g(f"R10{suf}_hi"),
                             "R10_draws": int(c["R10"]), "R10_R1": g(f"R10_R1{suf}"), "R10_R1_lo": g(f"R10_R1{suf}_lo"),
                             "R10_R1_hi": g(f"R10_R1{suf}_hi"), "R10_R1_draws": int(c["R10_R1"])})
    FR = pd.DataFrame(fam_rows)
    FR.to_csv(OUT / "family_R1_R10.csv", index=False)

    write_report(st, D1, SH, HS, TDD, TDS, RG, FR, cnt, checks, fam_req, fam_l1, time.time() - t0)
    print(f"done in {time.time() - t0:.0f} s")
    return 0


def write_report(st, D1, SH, HS, TDD, TDS, RG, FR, cnt, checks, fam_req, fam_l1, secs) -> None:
    L = []
    a = L.append
    a("# Exploratory analysis after the single pre-registered run (2026-12-10)\n")
    a("**Post hoc.** Nothing here was pre-registered; nothing here amends simrel/reports/taq_xsec.md, the plan or the addenda, "
      "and no committed result was changed. Inputs: results/simrel/goal2/taq_xsec/ (commit ee30c12), the per-stock-day files on "
      "disk (data/taq_xsec/analysis_stockdays.parquet; data/taq_xsec/days/ for section 4), and the simulated episodes the run used. "
      "Code: simrel/experiments/taq_xsec_exploratory.py; tables: results/simrel/goal2/taq_xsec_exploratory/ (full precision). "
      f"Run time {secs / 60:.1f} min. Values below are rounded to 4 decimals for display only; bounds with |x| < 1e-12 print as 0.\n")
    a("## 0. Reconciliation with the committed run\n")
    for c in checks:
        a(f"- {c}")
    a("")
    a("**Units and the family values.** A stock's S4 in bp is the mean over its windows of the window gap in ticks times that "
      "day's tick in bp (equivalently the committed `S4_h_bp`), with the run's day draws (`default_rng([20261129, permno])`, 2,000). "
      "The family values named in the request (agent-mix -1.98, latent -1.41, queue-reactive -0.36 bp) are the 30 s S4 of "
      "simrel/reports/reversal_check.md, which is the **lot-100** backtest. The stocks' S4 is the lot-1 backtest (plan section 7). "
      "Shares are therefore reported against both: the requested values, and the families' lot-1 values at 30 s from horizons.csv "
      f"({', '.join(f'{f} {fam_l1[f]:.4f}' for f in FAMILIES)} bp), which match the stocks' lot.\n")
    tick_counts = st.groupby(["variant", "tick_group"]).size().unstack(fill_value=0)
    a("Retained stocks by tick group (stock's mean tick in bp over valid days):\n")
    a(table(tick_counts.reset_index(), ["variant"] + [g for g, _, _ in TICK_GROUPS if g in tick_counts.columns]))
    a("")

    stat_cols = STATS
    a("## 1. S4 in basis points\n")
    for v in A.VARIANTS:
        a(f"### 1.{list(A.VARIANTS).index(v) + 1} {v}\n")
        for h in A.HORIZONS:
            x = D1[(D1["variant"] == v) & (D1["subset"] == "all stocks") & (D1["horizon_s"] == h)]
            a(f"**{h} s**, distribution across stocks of S4 (bp):\n")
            a(table(x, ["group"] + stat_cols))
            a("")
        for label in SH["family_values"].unique():
            a(f"Share of stocks whose 95% interval for the 30 s S4 (bp) lies at or below the family value; family values: {label}. "
              "share [Wilson 95%] (k / n):\n")
            a(share_grid(SH[SH["subset"] == "all stocks"], v, label))
            a("")

    a("## 2. S4 relative to the half-spread (30 s)\n")
    a("Half-spread in bp per stock-day = mean quoted spread on the 30 s grid (ticks) x tick (bp) / 2; the stock's mean half-spread "
      "is the mean over its valid days. The ratio is S4 (bp) / mean half-spread (bp); its per-stock 95% interval (stocks_bp.csv) "
      "uses the same day draws for numerator and denominator.\n")
    for v in A.VARIANTS:
        for m in ("S4_30 / mean half-spread", "mean half-spread (bp)"):
            a(f"**{v}: {m}**\n")
            a(table(HS[(HS["variant"] == v) & (HS["measure"] == m)], ["group"] + stat_cols))
            a("")
        s = st[st["variant"] == v]
        k_lo = int((s["S4_30_over_half_spread_hi"] < 0).sum())
        k_hi = int((s["S4_30_over_half_spread_lo"] > 0).sum())
        a(f"{v}: stocks whose interval for the ratio lies entirely below 0: {k_lo} of {len(s)}; entirely above 0: {k_hi} of {len(s)}.\n")

    a("## 3. Same-tick comparison: stocks with 5 <= tick_bp <= 20\n")
    for v in A.VARIANTS:
        s = st[(st["variant"] == v) & (st["tick_bp"] >= 5) & (st["tick_bp"] <= 20)]
        a(f"### 3.{list(A.VARIANTS).index(v) + 1} {v}: {len(s)} stocks\n")
        for h in A.HORIZONS:
            x = D1[(D1["variant"] == v) & (D1["subset"] == "5 <= tick_bp <= 20") & (D1["horizon_s"] == h)]
            x = x[x["n"] > 0]
            a(f"**{h} s**, S4 (bp) across these stocks (groups with no stock omitted):\n")
            a(table(x, ["group"] + stat_cols))
            a("")
        for label in SH["family_values"].unique():
            sub = SH[(SH["subset"] == "5 <= tick_bp <= 20") & (SH["n_stocks"] > 0)]
            a(f"Shares at or below the family value at 30 s; family values: {label} (groups with no stock omitted):\n")
            a(share_grid(sub, v, label))
            a("")

    a("## 4. Time of day in bp: 09:45 to 10:15 against 10:15 to 15:45 (30 s)\n")
    a("Windows 0 to 2 of the 600 s grid (09:45 to 10:15) against windows 3 to 35. Each stock's S4 in each part is the mean window "
      "gap (bp) in that part over its valid days, with the same day draws. The family values are whole-episode values (the "
      "simulated episodes have no time of day).\n")
    for v in A.VARIANTS:
        a(f"**{v}**, S4 (bp) across stocks:\n")
        x = TDD[TDD["variant"] == v]
        a(table(x, ["part"] + stat_cols))
        a("")
        for label in TDS["family_values"].unique():
            y = TDS[(TDS["variant"] == v) & (TDS["family_values"] == label)]
            a(f"Share at or below the family value; family values: {label}:\n")
            out = ["| part | stocks | " + " | ".join(f"{f} ({fmt(y[y['family'] == f]['family_bp'].iloc[0], 3)} bp)" for f in FAMILIES) + " | NaN intervals |",
                   "|" + "---|" * (3 + len(FAMILIES))]
            for part in ("open", "rest"):
                g = y[y["part"] == part]
                out.append(f"| {part} | {int(g['n_stocks'].iloc[0])} | " + " | ".join(share_cell(g[g["family"] == f].iloc[0]) for f in FAMILIES)
                           + f" | {int(g['n_interval_nan'].max())} |")
            a("\n".join(out))
            a("")

    a("## 5. Regressions in bp beside the tick versions (plan section 8 specification)\n")
    a("Same regressors, stock-days and two-way clustering (stock, day) as regressions.csv; the dependent variable is the "
      "stock-day S4 or S3 at 30 s times that day's tick in bp. Significance: |t| >= 1.96.\n")
    for v in A.VARIANTS:
        for dep in ("S4_30", "S3_30"):
            x = RG[(RG["variant"] == v) & (RG["dependent"] == dep)].copy()
            x["sign_change"] = x["sign_change"].map({True: "yes", False: ""})
            r0 = x.iloc[0]
            a(f"**{v}, {dep}** (N ticks {r0.n_obs_ticks:,}, N bp {r0.n_obs_bp:,}; R² ticks {r0.r2_ticks:.4f}, bp {r0.r2_bp:.4f}; "
              f"eigenvalues clipped (bp) {r0.eig_clipped_bp}; excluded non-finite (bp) {r0.n_excluded_nonfinite_bp}):\n")
            a(table(x, ["regressor", "coef_ticks", "t_ticks", "coef_bp", "t_bp", "sign_change", "significance_change"],
                    ["regressor", "coef (ticks)", "t (ticks)", "coef (bp)", "t (bp)", "sign change", "significance change"]))
            a("")
    ch = RG[(RG["sign_change"]) | (RG["significance_change"] != "")]
    if len(ch):
        a("Changes between the tick and bp versions:\n")
        for r in ch.itertuples():
            parts = []
            if r.sign_change:
                parts.append("sign changes")
            if r.significance_change:
                parts.append(f"significance {r.significance_change}")
            a(f"- {r.variant}, {r.dependent}, {r.regressor}: {' and '.join(parts)} (t {r.t_ticks:.2f} in ticks, {r.t_bp:.2f} in bp).")
    else:
        a("No coefficient changes sign or significance.")
    a("")

    a("## 6. Bootstrap note: simulated families' R1, R10 and R10/R1 (30 s, ticks)\n")
    a("Intervals resample markets, then episodes (2,000 draws, the committed seeds). The committed run's interval function drops "
      "non-finite draws without reporting them; the counts of valid draws are given here. A draw is non-finite when its R1 "
      "denominator is 0, or when a count is 0.\n")
    a(table(FR, ["family", "version", "R1", "R1_lo", "R1_hi", "R1_draws", "R10", "R10_lo", "R10_hi", "R10_draws", "R10_R1", "R10_R1_lo",
                 "R10_R1_hi", "R10_R1_draws"],
            ["family", "version", "R1", "lo", "hi", "valid draws", "R10", "lo", "hi", "valid draws", "R10/R1", "lo", "hi", "valid draws"]))
    a("")
    bad = cnt[cnt["valid_draws"] < A.N_BOOT]
    if len(bad):
        a("Every family interval with fewer than 2,000 valid draws (all statistics, both versions):\n")
        a(table(bad.assign(version=bad["version"].map({"_30sw": "within windows", "_30s": "across windows"})), ["family", "version", "stat", "valid_draws"]))
    else:
        a("All family intervals rest on 2,000 valid draws.")
    a("")
    REPORT.write_text("\n".join(L))


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 7))
