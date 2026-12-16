"""EXPLORATORY: TAQ cross-section (paper Section 7) by tick-size regime. Plan: simrel/reports/taq_xsec_ticksplit_plan.md
(SHA-256 5a32b341e43ca101584b1af058b487333f11d0b1eb21bbd12d0c4ad0bfa130bf, recorded 16 Dec 2026 14:15 before any
statistic was computed). Designed after the pre-registered run; thresholds proposed by a co-author. Option (i) of plan
section 6 was chosen: the 09:45-10:15 quantities not stored (S3 in bp and ticks, S4 in ticks, half-spread) are
recomputed from the per-stock-day files already pulled (data/taq_xsec/days/), with the run's own functions and day draws.
No raw TAQ, no WRDS.

Stage 1 (open):  per stock, variant and valid day, for windows 0-2 of the 600 s grid (09:45-10:15) at 30 s:
                 S3 regression sums (bp, ticks), S4 window gaps (bp, ticks), mean quoted spread (ticks). Whole-day
                 values are recomputed alongside and must reproduce stocks.csv and tod_stocks.csv (asserts).
                 Written to data/taq_xsec/ticksplit_open_stockdays.parquet (data/ is never committed).
Stage 2 (stats): groups, statistics, criterion, tables, figure, report.

    python simrel/exploratory/taq_xsec_ticksplit.py [procs]     # both stages (stage 1 skipped if its file exists)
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
EXPL = ROOT / "results" / "simrel" / "goal2" / "taq_xsec_exploratory"
OUT = ROOT / "results" / "simrel" / "goal2" / "taq_xsec_ticksplit"
REPORT = ROOT / "simrel" / "reports" / "taq_xsec_ticksplit.md"
OPEN_PARQUET = A.DATA / "ticksplit_open_stockdays.parquet"
PLAN_SHA = "5a32b341e43ca101584b1af058b487333f11d0b1eb21bbd12d0c4ad0bfa130bf"
OPEN_WINDOWS = 3  # windows 0, 1, 2 of the 600 s grid: 09:45-10:15
OPEN_BINS = 1800 // A.H0  # 30 s return bins j < 60 lie in 09:45-10:15 (the run's half-hour 0 convention)
OPEN_GRID = 1800 // 5  # 5 s grid points 0..359
SEED2 = 20261216
N_BOOT = 2000
FAM_PLAN = {"agent-mix": -1.885, "latent": -1.377, "queue-reactive": -0.326}
VAR_I = {"C-filtered": 0, "D": 1}


# ====================================================================== stage 1
def open_job(args):
    warnings.filterwarnings("ignore")
    permno, days, qty = args
    for d in days:
        if d["status"] == "file":
            d["df"] = A.read_day(Path(d["path"]))
    out = []
    for vname, v in A.VARIANTS.items():
        if vname not in qty:
            continue
        valid, _ = A.day_status(days, v)
        for day, inp in valid:
            bid, ask, tr = inp["bid"], inp["ask"], inp["trades"]
            seg = RV.segment_summary(bid, ask, tr, A.TICK_U, bin_s=float(A.H0))
            x, y, j = A.s3_index(bid, ask, tr, float(A.H0))
            assert np.array_equal(x.astype(np.float32), seg["s3_x"])
            wi = A.window_index(bid, ask, float(A.H0))
            tick_bp = A.TICK_U / seg["mean_mid"] * 1e4
            g = np.array([(lambda r: r["p6"] - r["twap"])(RV.backtest(w["mid"], w["vol"], w["signed"], qty[vname], "sell", False, w["bid"], w["ask"], lot=1))
                          for w in seg["windows"]], float)
            op, oj = wi < OPEN_WINDOWS, j < OPEN_BINS
            yt = y / tick_bp
            sp = ask[:OPEN_GRID] - bid[:OPEN_GRID]
            ok = np.isfinite(sp) & np.isfinite(0.5 * (ask[:OPEN_GRID] + bid[:OPEN_GRID])) & (sp > 0)
            r = {"variant": vname, "permno": permno, "day": day, "tick_bp": tick_bp,
                 "spread_ticks_all": seg["spread_sum"] / seg["spread_n"] / A.TICK_U if seg["spread_n"] else np.nan,
                 "spread_ticks_open": float(sp[ok].mean() / A.TICK_U) if ok.any() else np.nan,
                 "g_bp_all": float(g.sum()), "n_all": len(g), "g_bp_open": float(g[op].sum()), "g_t_open": float((g[op] / tick_bp).sum()),
                 "n_open": int(op.sum())}
            for tag, s in (("s3b_all", A.sums5(x, y)), ("s3t_all", A.sums5(x, yt)), ("s3b_open", A.sums5(x[oj], y[oj])), ("s3t_open", A.sums5(x[oj], yt[oj]))):
                for i, nm in enumerate(("n", "sx", "sy", "sxx", "sxy")):
                    r[f"{tag}_{nm}"] = float(s[i])
            out.append(r)
    return out


def stage1(stocks: pd.DataFrame, procs: int) -> pd.DataFrame:
    cfg = A.real_cfg(procs)
    sample, keep = cfg["sample"], stocks[stocks["retained"]]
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
    import multiprocessing as mp
    rows, t0 = [], time.time()
    with mp.get_context("spawn").Pool(procs) as pool:
        for i, res in enumerate(pool.imap_unordered(open_job, jobs, chunksize=1)):
            rows += res
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                print(f"{time.strftime('%H:%M:%S')} open {i + 1}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    return pd.DataFrame(rows)


def stock_open(sd: pd.DataFrame, stocks: pd.DataFrame, tod: pd.DataFrame, run_sd: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Stock-level open statistics with the run's day draws; asserts reproduction of the committed values."""
    st = stocks.set_index(["variant", "permno"])
    td = tod.set_index(["variant", "permno"])
    rsd = run_sd.set_index(["variant", "permno", "day"])
    rows, dev = [], {"S3_30_bp": 0.0, "S3_30_t": 0.0, "S4_30_bp": 0.0, "spread": 0.0, "tick": 0.0, "S4_open_bp": 0.0, "S4_open_bp_hi": 0.0, "days": 0}
    for (v, p), x in sd.groupby(["variant", "permno"], sort=False):
        x = x.sort_values("day")
        n = len(x)
        idx = A.boot_idx(p, n)
        s = st.loc[(v, p)]
        dev["days"] += int(n != s["n_valid_days"])
        r = {"variant": v, "permno": p, "n_days": n}
        for tag, col in (("s3b_all", "S3_30_bp"), ("s3t_all", "S3_30_t")):
            S = x[[f"{tag}_{k}" for k in ("n", "sx", "sy", "sxx", "sxy")]].to_numpy()
            dev[col] = max(dev[col], abs(float(A.slope(S.sum(0))) - s[col]) / max(1.0, abs(s[col])))
        dev["S4_30_bp"] = max(dev["S4_30_bp"], abs(x.g_bp_all.sum() / x.n_all.sum() - s["S4_30_bp"]) / max(1.0, abs(s["S4_30_bp"])))
        rr = rsd.loc[[(v, p, d) for d in x.day]]
        dev["spread"] = max(dev["spread"], float(np.nanmax(np.abs(x.spread_ticks_all.to_numpy() - rr.spread_ticks.to_numpy()))))
        dev["tick"] = max(dev["tick"], float(np.nanmax(np.abs(x.tick_bp.to_numpy() - rr.tick_bp.to_numpy()))))
        for unit, tag in (("bp", "s3b_open"), ("t", "s3t_open")):
            S = x[[f"{tag}_{k}" for k in ("n", "sx", "sy", "sxx", "sxy")]].to_numpy()
            r[f"S3_open_{unit}"] = float(A.slope(S.sum(0)))
            r[f"S3_open_{unit}_lo"], r[f"S3_open_{unit}_hi"] = A.pct(A.slope(S[idx].sum(1)))
        w = x.n_open.to_numpy(float)
        for unit in ("bp", "t"):
            g = x[f"g_{unit}_open"].to_numpy()
            r[f"S4_open_{unit}"] = g.sum() / w.sum() if w.sum() else np.nan
            r[f"S4_open_{unit}_lo"], r[f"S4_open_{unit}_hi"] = A.pct(A.ratio_draws(g, w, idx))
        r["n_windows_open"] = int(w.sum())
        r["half_spread_open_bp_mean"] = float(np.nanmean(x.spread_ticks_open * x.tick_bp / 2.0))
        t = td.loc[(v, p)]
        dev["S4_open_bp"] = max(dev["S4_open_bp"], abs(r["S4_open_bp"] - t["S4_open_bp"]) / max(1.0, abs(t["S4_open_bp"])))
        dev["S4_open_bp_hi"] = max(dev["S4_open_bp_hi"], abs(r["S4_open_bp_hi"] - t["S4_open_bp_hi"]) / max(1.0, abs(t["S4_open_bp_hi"])))
        rows.append(r)
    checks = [f"Stage 1 reproduces the committed values for all {len(rows)} stock-variants (largest relative differences): "
              + ", ".join(f"{k} {v:.1e}" for k, v in dev.items() if k != "days") + f"; stock-variants whose valid-day count differs from stocks.csv: {dev['days']}."]
    assert dev["days"] == 0 and max(v for k, v in dev.items() if k != "days") < 1e-6, dev
    return pd.DataFrame(rows), checks


# ====================================================================== stage 2
def split_groups(med: pd.DataFrame) -> pd.DataFrame:
    g = med.copy()
    g["A"] = np.select([g.tick_med >= 1.5, g.tick_med >= 0.4], ["large", "medium"], "small")
    g["B"] = np.select([g.spread_med <= 1.5, g.spread_med <= 3.0], ["large-tick", "medium"], "small-tick")
    g["A_tercile"] = ""
    for v, x in g.groupby("variant"):
        c1, c2 = np.quantile(x.tick_med, [1 / 3, 2 / 3])
        g.loc[x.index, "A_tercile"] = np.select([x.tick_med <= c1, x.tick_med <= c2], ["T1 (smallest tick)", "T2"], "T3 (largest tick)")
        g.loc[x.index, "tercile_cuts"] = f"{c1:.3f}, {c2:.3f}"
    return g


SPLITS = {"A": ("A", ["large", "medium", "small"]), "A_terciles": ("A_tercile", ["T3 (largest tick)", "T2", "T1 (smallest tick)"]),
          "B": ("B", ["large-tick", "medium", "small-tick"])}


def med_ci(vals: np.ndarray, idx: np.ndarray) -> tuple[float, float, float]:
    v = np.asarray(vals, float)
    return float(np.nanmedian(v)), *A.pct(np.nanmedian(v[idx], axis=1))


def share(k: int, n: int) -> dict:
    lo, hi = A.wilson(k, n)
    lo, hi = max(0.0, lo), min(1.0, hi)  # float noise at k = 0 or k = n
    return {"k": k, "n": n, "share": k / n if n else np.nan, "lo": lo, "hi": hi}


def group_stats(s: pd.DataFrame, fam: dict) -> list:
    rows = []
    for split, (col, order) in SPLITS.items():
        for v in A.VARIANTS:
            for gi, grp in enumerate(order):
                x = s[(s.variant == v) & (s[col] == grp)]
                n = len(x)
                idx = np.random.default_rng([SEED2, list(SPLITS).index(split), VAR_I[v], gi]).integers(0, n, size=(N_BOOT, n))
                for period in ("day", "open"):
                    if period == "day":
                        c = {"S3_bp": "S3_30_bp", "S3_t": "S3_30_t", "S4_bp": "S4_30_bp", "S4_t": "S4_30_t", "hi": "S4_30_bp_hi", "hs": "half_spread_bp_mean"}
                    else:
                        c = {"S3_bp": "S3_open_bp", "S3_t": "S3_open_t", "S4_bp": "S4_open_bp", "S4_t": "S4_open_t", "hi": "S4_open_bp_hi", "hs": "half_spread_open_bp_mean"}
                    r = {"split": split, "variant": v, "group": grp, "period": period, "n": n}
                    for k in ("S3_bp", "S3_t", "S4_bp", "S4_t"):
                        r[f"med_{k}"], r[f"med_{k}_lo"], r[f"med_{k}_hi"] = med_ci(x[c[k]], idx)
                    ratio = 100.0 * x[c["S4_bp"]].to_numpy() / x[c["hs"]].to_numpy()
                    r["med_S4_pct_hs"], r["med_S4_pct_hs_lo"], r["med_S4_pct_hs_hi"] = med_ci(ratio, idx)
                    if period == "open":  # secondary: open S4 against the whole-day half-spread (plan 4b before option (i))
                        r2 = 100.0 * x[c["S4_bp"]].to_numpy() / x["half_spread_bp_mean"].to_numpy()
                        r["med_S4_pct_hs_dayhs"], r["med_S4_pct_hs_dayhs_lo"], r["med_S4_pct_hs_dayhs_hi"] = med_ci(r2, idx)
                    r["med_hs_bp"] = float(x[c["hs"]].median())
                    for f, val in fam.items():
                        sh = share(int((x[c["hi"]] <= val).sum()), n)
                        for k2, v2 in sh.items():
                            r[f"reach_{f}_{k2}"] = v2
                    gain = -x[c["S4_bp"]].to_numpy()
                    hs = x[c["hs"]].to_numpy()
                    for thr in (10, 50):
                        sh = share(int((gain > thr / 100.0 * hs).sum()), n)
                        for k2, v2 in sh.items():
                            r[f"gain_gt{thr}_{k2}"] = v2
                    # criterion: median gain / hs < 10% and share reaching agent-mix < 5% (point estimates)
                    r["crit1_med_gain_pct_hs"] = -r["med_S4_pct_hs"]
                    r["crit1_upper"] = -r["med_S4_pct_hs_lo"]
                    r["crit2_share_agentmix"] = r["reach_agent-mix_share"]
                    r["crit2_upper"] = r["reach_agent-mix_hi"]
                    r["pass1"] = bool(r["crit1_med_gain_pct_hs"] < 10.0)
                    r["pass2"] = bool(r["crit2_share_agentmix"] < 0.05)
                    r["pass"] = r["pass1"] and r["pass2"]
                    r["flag_small_n"] = n < 40
                    rows.append(r)
    return rows


def fmt(x, d=3, sign=True):
    if x is None or not np.isfinite(x):
        return "--"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def latex_table(G: pd.DataFrame, split: str) -> str:
    g = G[G.split == split]
    L = ["% EXPLORATORY. Columns: median S3 (bp), median S4 (bp) and (ticks), median S4 as % of half-spread, all with stock-bootstrap 95% intervals;",
         "% share reaching agent-mix (S4 interval upper bound <= -1.885 bp) with Wilson 95%; criterion pass/fail.",
         "\\begin{tabular}{llrlllllc}", "\\toprule",
         "Variant & Group & $n$ & S3 (bp) & S4 (bp) & S4 (ticks) & S4 / half-spread (\\%) & Reach agent-mix & Negligible \\\\"]
    for period, lab in (("day", "Whole day (09:45--15:45)"), ("open", "09:45--10:15")):
        L += ["\\midrule", f"\\multicolumn{{9}}{{l}}{{\\emph{{{lab}}}}} \\\\"]
        for _, r in g[g.period == period].iterrows():
            grp = r.group.replace("T1 (smallest tick)", "T1 (smallest)").replace("T3 (largest tick)", "T3 (largest)") + ("$^\\dagger$" if r.flag_small_n else "")
            L.append(f"{r.variant} & {grp} & {r.n} & ${fmt(r.med_S3_bp)}$ [${fmt(r.med_S3_bp_lo)}$, ${fmt(r.med_S3_bp_hi)}$] & "
                     f"${fmt(r.med_S4_bp)}$ [${fmt(r.med_S4_bp_lo)}$, ${fmt(r.med_S4_bp_hi)}$] & "
                     f"${fmt(r.med_S4_t, 4)}$ [${fmt(r.med_S4_t_lo, 4)}$, ${fmt(r.med_S4_t_hi, 4)}$] & "
                     f"${fmt(r.med_S4_pct_hs, 1)}$ [${fmt(r.med_S4_pct_hs_lo, 1)}$, ${fmt(r.med_S4_pct_hs_hi, 1)}$] & "
                     f"{int(r['reach_agent-mix_k'])}/{r.n} [{100 * r['reach_agent-mix_lo']:.1f}, {100 * r['reach_agent-mix_hi']:.1f}]\\% & "
                     f"{'pass' if r['pass'] else 'fail'} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "% $^\\dagger$ fewer than 40 stocks; not interpreted on its own."]
    return "\n".join(L)


def md_rows(G: pd.DataFrame, split: str) -> list:
    g = G[G.split == split]
    L = ["| Period | Variant | Group | n | S3 bp | S3 ticks | S4 bp | S4 ticks | S4 / half-spread % | median half-spread bp |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in g.itertuples():
        L.append(f"| {r.period} | {r.variant} | {r.group}{' †' if r.flag_small_n else ''} | {r.n} | {fmt(r.med_S3_bp)} [{fmt(r.med_S3_bp_lo)}, {fmt(r.med_S3_bp_hi)}] | "
                 f"{fmt(r.med_S3_t, 4)} [{fmt(r.med_S3_t_lo, 4)}, {fmt(r.med_S3_t_hi, 4)}] | {fmt(r.med_S4_bp)} [{fmt(r.med_S4_bp_lo)}, {fmt(r.med_S4_bp_hi)}] | "
                 f"{fmt(r.med_S4_t, 4)} [{fmt(r.med_S4_t_lo, 4)}, {fmt(r.med_S4_t_hi, 4)}] | {fmt(r.med_S4_pct_hs, 1)} [{fmt(r.med_S4_pct_hs_lo, 1)}, {fmt(r.med_S4_pct_hs_hi, 1)}] | "
                 f"{fmt(r.med_hs_bp, 3, False)} |")
    L += ["", "| Period | Variant | Group | n | reach agent-mix | reach latent | reach queue-reactive | gain > 10% hs | gain > 50% hs |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in g.iterrows():
        cells = []
        for pre in ("reach_agent-mix", "reach_latent", "reach_queue-reactive", "gain_gt10", "gain_gt50"):
            cells.append(f"{int(r[pre + '_k'])}/{int(r[pre + '_n'])} = {100 * r[pre + '_share']:.1f}% [{100 * r[pre + '_lo']:.1f}, {100 * r[pre + '_hi']:.1f}]")
        L.append(f"| {r.period} | {r.variant} | {r.group}{' †' if r.flag_small_n else ''} | {r.n} | " + " | ".join(cells) + " |")
    return L


def figure(s: pd.DataFrame, fam: dict) -> pd.DataFrame:
    sys.path.insert(0, str(ROOT / "simrel" / "reports"))
    import paper_style as P
    fig, axes = P.figure(P.FULL, 4.8, nrows=2, ncols=2, sharey=True)
    vals = []
    for i, (split, title) in enumerate((("A", "Split A: relative tick"), ("B", "Split B: spread in ticks"))):
        col, order = SPLITS[split]
        for j, v in enumerate(A.VARIANTS):
            ax = axes[i, j]
            data, labels = [], []
            for grp in order:
                y = s[(s.variant == v) & (s[col] == grp)]["S4_30_bp"].to_numpy()
                data.append(y)
                labels.append(f"{grp}\nn = {len(y)}")
                q = np.percentile(y, [5, 25, 50, 75, 95])
                vals.append({"split": split, "variant": v, "group": grp, "n": len(y), "p5": q[0], "p25": q[1], "median": q[2], "p75": q[3], "p95": q[4],
                             "min": y.min(), "max": y.max()})
            ax.boxplot(data, whis=(5, 95), showfliers=False, widths=0.5, medianprops=dict(color=P.INK, lw=P.LW),
                       boxprops=dict(color=P.INK, lw=0.8), whiskerprops=dict(color=P.INK, lw=0.8), capprops=dict(color=P.INK, lw=0.8))
            ax.set_xticks(range(1, len(order) + 1), labels)
            for f, val in fam.items():
                spec = P.FAMILY[f]
                ax.axhline(val, color=spec["color"], lw=P.LW, ls="--", label=f"{spec['label']} (" + f"{val:+.3f}".replace("-", "\u2212") + ")", zorder=0.5)
            ax.axhline(0, color=P.GRIDC, lw=0.6, zorder=0.2)
            P.style_axes(ax)
            P.panel(ax, "abcd"[2 * i + j], f"{title}, {v}")
            if j == 0:
                ax.set_ylabel("S4 at 30 s (bp)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, title="family S4 at 30 s, lot 1 (bp)", title_fontsize=P.TICK_PT)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    P.save(fig, OUT / "fig_xsec_ticksplit.pdf")
    return pd.DataFrame(vals)


def main(procs: int) -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    stocks = pd.read_csv(RUN / "stocks.csv", float_precision="round_trip")
    stocks = stocks[stocks.retained].copy()
    if not OPEN_PARQUET.exists():
        stage1(stocks, procs).to_parquet(OPEN_PARQUET, index=False)
    sd = pd.read_parquet(OPEN_PARQUET)
    run_sd = pd.read_parquet(A.DATA / "analysis_stockdays.parquet")
    tod = pd.read_csv(EXPL / "tod_stocks.csv", float_precision="round_trip")
    so, checks = stock_open(sd, stocks, tod, run_sd)
    sbp = pd.read_csv(EXPL / "stocks_bp.csv", float_precision="round_trip")[["variant", "permno", "half_spread_bp_mean"]]
    med = run_sd.groupby(["variant", "permno"])[["tick_bp", "spread_ticks"]].median().rename(columns={"tick_bp": "tick_med", "spread_ticks": "spread_med"}).reset_index()
    grp = split_groups(med)
    s = stocks.merge(grp, on=["variant", "permno"]).merge(so, on=["variant", "permno"]).merge(sbp, on=["variant", "permno"])
    assert len(s) == len(stocks) == 857, len(s)
    sizes = {v: (x.A.value_counts().to_dict(), x.B.value_counts().to_dict()) for v, x in s.groupby("variant")}
    assert sizes["C-filtered"] == ({"large": 330, "medium": 94, "small": 15}, {"small-tick": 281, "medium": 88, "large-tick": 70}), sizes
    assert sizes["D"] == ({"large": 309, "medium": 94, "small": 15}, {"small-tick": 260, "medium": 88, "large-tick": 70}), sizes
    checks.append("Group sizes equal those in the plan (sections 2 and 3).")
    fam = FAM_PLAN
    h = pd.read_csv(A.HORIZONS_CSV)
    h = h[(h.side == "simulated") & (h.horizon_s == A.H0)].set_index("unit")["S4_lot1_both"]
    for f, val in FAM_PLAN.items():
        assert abs(h[f] - val) < 5e-4, (f, h[f])
    checks.append("Family values equal horizons.csv S4_lot1_both at 30 s to 3 decimals: " + ", ".join(f"{f} {h[f]:.4f}" for f in FAM_PLAN) + ".")
    s[["variant", "permno", "ticker", "decile", "tick_med", "spread_med", "A", "A_tercile", "tercile_cuts", "B"]].to_csv(OUT / "groups.csv", index=False)
    s[["variant", "permno", "ticker", "A", "A_tercile", "B", "S3_open_bp", "S3_open_bp_lo", "S3_open_bp_hi", "S3_open_t", "S3_open_t_lo", "S3_open_t_hi",
       "S4_open_bp", "S4_open_bp_lo", "S4_open_bp_hi", "S4_open_t", "S4_open_t_lo", "S4_open_t_hi", "n_windows_open", "half_spread_open_bp_mean",
       "half_spread_bp_mean"]].to_csv(OUT / "stocks_open.csv", index=False)
    G = pd.DataFrame(group_stats(s, fam))
    for split in SPLITS:
        G[G.split == split].to_csv(OUT / f"split_{split}.csv", index=False)
    crit = G[["split", "variant", "group", "period", "n", "flag_small_n", "crit1_med_gain_pct_hs", "crit1_upper", "pass1", "crit2_share_agentmix",
              "crit2_upper", "pass2", "pass"]]
    crit.to_csv(OUT / "criterion.csv", index=False)
    FV = figure(s, fam)
    FV.to_csv(OUT / "fig_xsec_ticksplit_values.csv", index=False)
    write_report(G, crit, checks, s)
    print(f"done in {time.time() - t0:.0f} s")
    return 0


def write_report(G, crit, checks, s) -> None:
    L = ["# TAQ cross-section by tick-size regime (EXPLORATORY)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `simrel/exploratory/taq_xsec_ticksplit.py`. Plan: `simrel/reports/taq_xsec_ticksplit_plan.md` "
         f"(SHA-256 `{PLAN_SHA[:16]}…`, recorded before any statistic was computed). **Exploratory:** designed after the pre-registered run; thresholds "
         "proposed by a co-author. Not blind: S4 by other tick groups and S4 / half-spread were already reported in `taq_xsec_exploratory.md`. "
         "Plan section 6 option (i) was chosen: opening-window S3, S4 in ticks and the half-spread were recomputed from the pulled per-stock-day files "
         "(no raw TAQ, no WRDS).", "",
         "Conventions: 30 s horizon, lot 1. Medians over the group's stocks with stock-bootstrap 95% intervals (2,000 draws, "
         "`default_rng([20261216, split, variant, group])`). Shares with Wilson 95% intervals. 'Reach' = stock's own 95% interval for S4 (bp) at or "
         "below the family value (agent-mix −1.885, latent −1.377, queue-reactive −0.326). Timing gain = −S4 (bp). Half-spread = mean over valid days of "
         "the day's mean quoted half-spread in bp (whole day), or of the 09:45–10:15 mean (open). † = fewer than 40 stocks.", "",
         "## Checks", ""] + [f"- {c}" for c in checks] + ["",
         "## Criterion: economically negligible", "",
         "Pass = median timing gain below 10% of the half-spread AND share reaching agent-mix below 5% (point estimates). Upper bounds shown, not used.", "",
         "| Split | Period | Variant | Group | n | median gain / hs % [upper] | share reach agent-mix [Wilson upper] | verdict |", "|---|---|---|---|---|---|---|---|"]
    for _, r in crit.iterrows():
        L.append(f"| {r.split} | {r.period} | {r.variant} | {r.group}{' †' if r.flag_small_n else ''} | {r.n} | {r.crit1_med_gain_pct_hs:+.1f} [{r.crit1_upper:+.1f}] | "
                 f"{100 * r.crit2_share_agentmix:.1f}% [{100 * r.crit2_upper:.1f}%] | {'**pass**' if r['pass'] else '**FAIL**'} |")
    for split, title in (("A", "Split A: relative tick, fixed groups (reported first)"), ("A_terciles", "Split A: relative-tick terciles"),
                         ("B", "Split B: quoted spread in ticks")):
        L += ["", f"## {title}", ""]
        if split == "A_terciles":
            L += ["Tercile cuts (bp): " + "; ".join(f"{v} {x.tercile_cuts.iloc[0]}" for v, x in s.groupby("variant")), ""]
        L += md_rows(G, split)
        L += ["", "LaTeX (table body, paste into a table environment):", "", "```latex", latex_table(G, split), "```"]
    open_dayhs = G[G.period == "open"][["split", "variant", "group", "med_S4_pct_hs_dayhs", "med_S4_pct_hs_dayhs_lo", "med_S4_pct_hs_dayhs_hi"]]
    L += ["", "## Opening window against the whole-day half-spread (secondary)", "",
          "| Split | Variant | Group | median S4 / whole-day hs % [95%] |", "|---|---|---|---|"]
    for r in open_dayhs.itertuples():
        L.append(f"| {r.split} | {r.variant} | {r.group} | {r.med_S4_pct_hs_dayhs:+.1f} [{r.med_S4_pct_hs_dayhs_lo:+.1f}, {r.med_S4_pct_hs_dayhs_hi:+.1f}] |")
    L += ["", "## Files", "", "`results/simrel/goal2/taq_xsec_ticksplit/`: groups.csv, stocks_open.csv, split_A.csv, split_A_terciles.csv, split_B.csv, "
          "criterion.csv, fig_xsec_ticksplit.pdf (S4 at 30 s, whole day, by group; boxes 25–75%, whiskers 5–95%, outliers not drawn; dashed lines the "
          "family values), fig_xsec_ticksplit_values.csv. Stock-day open quantities: data/taq_xsec/ticksplit_open_stockdays.parquet (not committed)."]
    REPORT.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 7))
