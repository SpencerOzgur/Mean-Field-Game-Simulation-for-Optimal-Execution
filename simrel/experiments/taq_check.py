"""
TAQ check (simrel/reports/taq_check_plan.md): can TAQ replace Nasdaq ITCH in the reversal statistics? A data-source
check on the 24 stock-days of the committed reversal check; no new stocks or days.

Runs in the project environment and reads the parquet files written by simrel/experiments/taq_download.py
(data/taq/, git-ignored).

    python simrel/experiments/taq_check.py reproduce [procs]   gate: reversal_check.real() into a scratch folder,
                                                               compared cell by cell with the committed real_table.csv
    python simrel/experiments/taq_check.py run [procs]         variants A to D, Lee-Ready accuracy, filters, horizons,
                                                               paired bootstrap, scale; writes results/simrel/goal2/taq_check/

Variants (all through simrel/metrics/reversal.py, 09:45 to 15:45, 5 s grid, 30 s bins, 600 s windows, lot 100):
A ITCH book mid + ITCH true sides (reversal_check.day_segment itself); B ITCH book mid + TAQ Nasdaq trades signed by
Lee-Ready; C NBBO mid + all TAQ trades signed by Lee-Ready; D (descriptive) NBBO mid + TAQ Nasdaq trades.
"""

from __future__ import annotations

import bisect
import pickle
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from simrel.configs import slices as CS  # noqa: E402
from simrel.data import lobster as L  # noqa: E402
from simrel.experiments import reversal_check as R  # noqa: E402
from simrel.metrics import reversal as RV  # noqa: E402

TAQ = ROOT / "data" / "taq"
OUT = ROOT / "results" / "simrel" / "goal2" / "taq_check"
RAW = OUT / "raw"
SYMBOLS, DAYS = R.SYMBOLS, R.DAYS
NS = L.NS
T0, T1 = R.DAY_START_S * NS, (R.DAY_START_S + R.DAY_LEN_S) * NS  # 09:45, 15:45
OPEN, CLOSE = (9 * 3600 + 30 * 60) * NS, 16 * 3600 * NS
NASDAQ = "Q"
MATCH_NS = 1_000_000  # 1 ms
VARIANTS = ["A", "B", "C", "D"]
DIFFS = [("B", "A"), ("C", "A"), ("D", "B"), ("C", "D")]
HORIZONS = [5, 10, 30, 60, 120]
LOTS = [100, 1]
N_BOOT, SEED_PAIRED = 2000, 20261129
BOUND_S4, BOUND_S3 = 0.05, 0.10


def units(p) -> np.ndarray:
    """Dollars to the ITCH units of the committed check (dollars x 10,000)."""
    return np.round(np.asarray(p, float) * 1e4).astype(np.int64)


# ---- TAQ: filters, NBBO, signing
def load_taq(sym: str, day: str) -> dict:
    tr = pd.read_parquet(TAQ / f"{sym}_{day}_trades.parquet")
    nb = pd.read_parquet(TAQ / f"{sym}_{day}_nbbo.parquet")
    f = {"symbol": sym, "day": day, "trades_raw": len(tr)}
    tr = tr[tr["sym_suffix"].isna()]
    f["trades_removed_suffix"] = f["trades_raw"] - len(tr)
    n = len(tr)
    tr = tr[tr["tr_corr"] == "00"]
    f["trades_removed_corr"] = n - len(tr)
    n = len(tr)
    tr = tr[(tr["t_ns"] >= OPEN) & (tr["t_ns"] < CLOSE)]
    f["trades_removed_time"] = n - len(tr)
    f["trades_kept"] = len(tr)
    tr = tr.sort_values(["t_ns", "tr_seqnum"], kind="stable").reset_index(drop=True)
    seg = tr[(tr["t_ns"] >= T0) & (tr["t_ns"] < T1)]
    f["trades_segment"], f["trades_segment_nasdaq"] = len(seg), int((seg["ex"] == NASDAQ).sum())
    f["segment_scond_counts"] = "; ".join(f"{k!s}:{v}" for k, v in seg["tr_scond"].fillna("").value_counts().items())

    f["nbbo_raw"] = len(nb)
    nb = nb[nb["sym_suffix"].isna()]
    f["nbbo_removed_suffix"] = f["nbbo_raw"] - len(nb)
    t = nb["t_ns"].to_numpy(np.int64)
    bid, ask = units(nb["best_bid"].fillna(0)), units(nb["best_ask"].fillna(0))
    pos = (bid > 0) & (ask > 0)
    locked, crossed = pos & (bid == ask), pos & (bid > ask)
    f["nbbo_removed_nonpositive"] = int((~pos).sum())
    f["nbbo_removed_locked"], f["nbbo_removed_crossed"] = int(locked.sum()), int(crossed.sum())
    # share of the segment's time during which the record in force (positive quotes) is locked or crossed
    tp, lp, cp = t[pos], locked[pos], crossed[pos]
    i = np.searchsorted(tp, T0, side="right") - 1
    inside = (tp > T0) & (tp < T1)
    dur = np.diff(np.r_[T0, tp[inside], T1]).astype(float)
    for name, st in (("locked", lp), ("crossed", cp)):
        state = np.r_[st[i] if i >= 0 else False, st[inside]]
        f[f"segment_time_share_{name}"] = float(dur[state].sum() / (T1 - T0))
    ok = pos & ~locked & ~crossed
    f["nbbo_kept"] = int(ok.sum())
    q = {"t": t[ok], "bid": bid[ok], "ask": ask[ok]}
    return {"trades": tr, "nbbo": q, "filters": f}


def nbbo_grid(q: dict) -> tuple[np.ndarray, np.ndarray]:
    """The valid NBBO in force at each 5 s grid time from 09:45 to 15:45 (last record at or before the grid time)."""
    g = T0 + (np.arange(0, R.DAY_LEN_S + 1e-9, RV.GRID_S) * NS).astype(np.int64)
    idx = np.searchsorted(q["t"], g, side="right") - 1
    bid = np.where(idx >= 0, q["bid"][np.clip(idx, 0, None)], np.nan).astype(float)
    ask = np.where(idx >= 0, q["ask"][np.clip(idx, 0, None)], np.nan).astype(float)
    return bid, ask


def lee_ready(tr: pd.DataFrame, q: dict) -> tuple[np.ndarray, np.ndarray]:
    """Sign (+1 buy, -1 sell, 0 unsigned) and rule (1 quote, 2 tick test, 0 unsigned) of every trade, in tape order.
    Quote: the last valid NBBO strictly before the trade. At the mid: tick test against the most recent earlier trade
    on the tape with a different price."""
    t = tr["t_ns"].to_numpy(np.int64)
    p = units(tr["price"])
    idx = np.searchsorted(q["t"], t, side="left") - 1
    have = idx >= 0
    m2 = np.where(have, q["bid"][np.clip(idx, 0, None)] + q["ask"][np.clip(idx, 0, None)], 0)
    quote = np.where(have, np.sign(2 * p - m2), 0).astype(int)
    d = np.r_[0, np.sign(np.diff(p))]
    nz = np.where(d != 0, np.arange(len(d)), 0)
    last = np.maximum.accumulate(nz)
    tick = np.where(last > 0, d[last], 0).astype(int)
    sign = np.where(quote != 0, quote, np.where(have, tick, 0))
    rule = np.where(~have, 0, np.where(quote != 0, 1, np.where(tick != 0, 2, 0)))
    return sign, rule


def trades_array(t_ns: np.ndarray, signed: np.ndarray) -> np.ndarray:
    k = (t_ns >= T0) & (t_ns < T1)
    return np.c_[(t_ns[k] - T0) / NS, signed[k]].astype(float)


# ---- ITCH
def itch_inputs(sym: str, day: str) -> dict:
    """The committed check's ITCH quote grid and executions (the code of reversal_check.day_segment)."""
    msg, book = L.load_day(CS.DATA_DIR, sym, day)
    t = msg[:, 0]
    a, b = np.searchsorted(t, R.DAY_START_S * NS, side="left"), np.searchsorted(t, (R.DAY_START_S + R.DAY_LEN_S) * NS, side="left")
    w = L.Window(sym, day, R.DAY_START_S, R.DAY_LEN_S, msg[a:b], book[a:b], book[a - 1])
    _, bid, ask = L.grid_quotes(w)
    bad = (ask >= L.EMPTY) | (bid <= -L.EMPTY) | (ask <= 0) | (bid <= 0)
    bid, ask = np.where(bad, np.nan, bid), np.where(bad, np.nan, ask)
    ex = w.message[(w.message[:, 1] == 4) | (w.message[:, 1] == 5)]
    tr = np.c_[(ex[:, 0] - R.DAY_START_S * NS) / NS, -ex[:, 5] * ex[:, 3]].astype(float)
    allex = msg[((msg[:, 1] == 4) | (msg[:, 1] == 5)) & (t >= OPEN) & (t < CLOSE)]
    return {"bid": bid, "ask": ask, "trades": tr, "exec": allex}


def match(taq_t, taq_p, taq_s, it_t, it_p, it_s) -> np.ndarray:
    """For each TAQ trade, the index of its ITCH execution (same price, same size, |dt| <= 1 ms; one to one, in time
    order, nearest unmatched execution), or -1."""
    groups = {}
    for j in np.argsort(it_t, kind="stable"):
        groups.setdefault((int(it_p[j]), int(it_s[j])), []).append(j)
    gt = {k: [int(it_t[j]) for j in v] for k, v in groups.items()}
    used = {k: np.zeros(len(v), bool) for k, v in groups.items()}
    out = np.full(len(taq_t), -1, dtype=np.int64)
    for i in np.argsort(taq_t, kind="stable"):
        k = (int(taq_p[i]), int(taq_s[i]))
        if k not in groups:
            continue
        ts, u, ti = gt[k], used[k], int(taq_t[i])
        lo = bisect.bisect_left(ts, ti - MATCH_NS)
        best, bd = -1, MATCH_NS + 1
        j = lo
        while j < len(ts) and ts[j] <= ti + MATCH_NS:
            if not u[j] and abs(ts[j] - ti) < bd:
                best, bd = j, abs(ts[j] - ti)
            j += 1
        if best >= 0:
            u[best] = True
            out[i] = groups[k][best]
    return out


# ---- one stock-day
def compact(seg: dict, qty: int) -> dict:
    """Horizon summary: what point estimates and bootstraps need (as reversal_horizons.compact, combined signal only)."""
    out = {k: seg[k] for k in ("s2_num", "s2_den", "s3_x", "s3_y", "n_bins", "mean_mid", "tick")}
    x, y = seg["s3_x"].astype(float), seg["s3_y"].astype(float)
    out["sums"] = (len(x), x.sum(), y.sum(), (x * x).sum(), (x * y).sum())
    for lot in LOTS:
        g = [RV.backtest(w["mid"], w["vol"], w["signed"], qty, "sell", False, w["bid"], w["ask"], lot=lot) for w in seg["windows"]]
        out[f"gap_{lot}"] = np.array([v["p6"] - v["twap"] for v in g])
    return out


def day_job(args):
    """Inputs and 30 s summaries of all variants for one stock-day, with timings and Lee-Ready accuracy."""
    sym, day = args
    warnings.filterwarnings("ignore")
    res = {"symbol": sym, "day": day}
    t0 = time.perf_counter()
    A = R.day_segment(sym, day)
    res["sec_A"] = time.perf_counter() - t0
    it = itch_inputs(sym, day)
    # the same inputs give the same summary as day_segment (guards itch_inputs against drift)
    chk = RV.segment_summary(it["bid"], it["ask"], it["trades"], float(L.TICK))
    assert chk["s1_num"] == A["s1_num"] and np.array_equal(chk["s3_x"], A["s3_x"]) and np.array_equal(chk["s3_y"], A["s3_y"])

    t0 = time.perf_counter()  # the TAQ-only path of variant C: read, filter, sign, grid, summary
    taq = load_taq(sym, day)
    tr, q = taq["trades"], taq["nbbo"]
    sign, rule = lee_ready(tr, q)
    t_ns = tr["t_ns"].to_numpy(np.int64)
    size = tr["size"].to_numpy(np.int64)
    nb_bid, nb_ask = nbbo_grid(q)
    trC = trades_array(t_ns, (sign * size).astype(float))
    C = RV.segment_summary(nb_bid, nb_ask, trC, float(L.TICK))
    res["sec_C_taq_processing"] = time.perf_counter() - t0
    isq = (tr["ex"] == NASDAQ).fillna(False).to_numpy(bool)
    trB = trades_array(t_ns[isq], (sign * size).astype(float)[isq])
    B = RV.segment_summary(it["bid"], it["ask"], trB, float(L.TICK))
    D = RV.segment_summary(nb_bid, nb_ask, trB, float(L.TICK))
    res["segs"] = {"A": A, "B": B, "C": C, "D": D}
    res["inputs"] = {"A": (it["bid"], it["ask"], it["trades"]), "B": (it["bid"], it["ask"], trB), "C": (nb_bid, nb_ask, trC), "D": (nb_bid, nb_ask, trB)}

    # filters and signing counts
    f = taq["filters"]
    seg = (t_ns >= T0) & (t_ns < T1)
    f.update({"segment_unsigned": int((seg & (sign == 0)).sum()), "segment_quote_rule": int((seg & (rule == 1)).sum()),
              "segment_tick_test": int((seg & (rule == 2)).sum()),
              "segment_shares_all": int(size[seg].sum()), "segment_shares_nasdaq": int(size[seg & isq].sum()),
              "itch_executions_segment": int(len(it["trades"])), "itch_shares_segment": float(np.abs(it["trades"][:, 1]).sum())})
    res["filters"] = f

    # mid agreement on the grid
    mi, mn = 0.5 * (it["bid"] + it["ask"]), 0.5 * (nb_bid + nb_ask)
    ok = np.isfinite(mi) & np.isfinite(mn)
    res["mid"] = {"grid_points": int(ok.sum()), "equal": int((mi[ok] == mn[ok]).sum()),
                  "abs_diff_bp_sum": float((np.abs(mi[ok] - mn[ok]) / mi[ok] * 1e4).sum()),
                  "nbbo_spread_ticks_mean": float(np.nanmean(nb_ask - nb_bid) / L.TICK), "itch_spread_ticks_mean": float(np.nanmean(it["ask"] - it["bid"]) / L.TICK)}

    # Lee-Ready accuracy on Nasdaq trades matched to ITCH executions (whole session 09:30 to 16:00; reported for the segment)
    ex = it["exec"]
    qi = np.where(isq)[0]
    m = match(t_ns[qi], units(tr["price"])[qi], size[qi], ex[:, 0], ex[:, 4], ex[:, 3])
    ex_seg = (ex[:, 0] >= T0) & (ex[:, 0] < T1)
    qseg = seg[qi]
    mm = m >= 0
    true = np.where(mm, -ex[np.clip(m, 0, None), 5], 0)
    s, r, sz = sign[qi], rule[qi], size[qi]
    sel = qseg & mm
    lr = {"symbol": sym, "day": day, "taq_nasdaq_trades": int(qseg.sum()), "taq_nasdaq_shares": int(sz[qseg].sum()),
          "matched_trades": int(sel.sum()), "matched_shares": int(sz[sel].sum()),
          "itch_executions": int(ex_seg.sum()), "itch_shares": int(ex[ex_seg, 3].sum()),
          "itch_executions_matched": int(len(np.intersect1d(m[sel], np.where(ex_seg)[0]))),
          "correct": int((sel & (s == true)).sum()), "correct_shares": int(sz[sel & (s == true)].sum()),
          "unsigned": int((sel & (s == 0)).sum()),
          "quote_rule_n": int((sel & (r == 1)).sum()), "quote_rule_correct": int((sel & (r == 1) & (s == true)).sum()),
          "tick_test_n": int((sel & (r == 2)).sum()), "tick_test_correct": int((sel & (r == 2) & (s == true)).sum()),
          "abs_dt_us_median": float(np.median(np.abs(t_ns[qi][sel] - ex[m[sel], 0])) / 1e3) if sel.any() else np.nan}
    res["lee_ready"] = lr
    return res


def horizon_job(args):
    """Horizon summaries of one stock-day and variant (C also with A's Q as the sensitivity 'C_qA')."""
    sym, day, var, inputs, qty = args
    warnings.filterwarnings("ignore")
    bid, ask, tr = inputs
    return {"symbol": sym, "day": day, "variant": var, **{h: compact(RV.segment_summary(bid, ask, tr, float(L.TICK), bin_s=float(h)), qty) for h in HORIZONS}}


# ---- statistics
def _slope(sums) -> float:
    n, sx, sy, sxx, sxy = sums
    den = sxx - sx * sx / n
    return (sxy - sx * sy / n) / den if den > 0 else np.nan


def _ci(v) -> tuple[float, float]:
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def paired(per_var: dict, rng, n_days: int) -> dict:
    """Paired day bootstrap of S3 slope and S4 for every variant and difference. per_var[v] = (sums (n_days, 5),
    gap sums (n_days,), gap counts (n_days,)). One draw of days serves every variant."""
    res = {f"{a}-{b}": {"S3": [], "S4": []} for a, b in DIFFS} | {v: {"S3": [], "S4": []} for v in per_var}
    for _ in range(N_BOOT):
        pick = rng.choice(np.arange(n_days), n_days)
        val = {}
        for v, (sums, gs, gn) in per_var.items():
            val[v] = (_slope(sums[pick].sum(0)), gs[pick].sum() / gn[pick].sum())
            res[v]["S3"].append(val[v][0])
            res[v]["S4"].append(val[v][1])
        for a, b in DIFFS:
            if a in val and b in val:
                res[f"{a}-{b}"]["S3"].append(val[a][0] - val[b][0])
                res[f"{a}-{b}"]["S4"].append(val[a][1] - val[b][1])
    return res


def sums_of(seg: dict) -> tuple:
    x, y = seg["s3_x"].astype(float), seg["s3_y"].astype(float)
    return (len(x), x.sum(), y.sum(), (x * x).sum(), (x * y).sum())


def reproduce(procs: int) -> bool:
    """Gate: reversal_check.real() with its output redirected, compared cell by cell with the committed table."""
    committed = pd.read_csv(R.OUT / "real_table.csv", float_precision="round_trip")
    out0, raw0 = R.OUT, R.RAW
    with tempfile.TemporaryDirectory() as tmp:
        R.OUT, R.RAW = Path(tmp), Path(tmp) / "raw"
        try:
            R.real(procs)
            new = pd.read_csv(Path(tmp) / "real_table.csv")
        finally:
            R.OUT, R.RAW = out0, raw0
    same_shape = list(new.columns) == list(committed.columns) and new.shape == committed.shape
    bad = [] if same_shape else ["shape"]
    if same_shape:
        for c in committed.columns:
            eq = (committed[c] == new[c]) | (committed[c].isna() & new[c].isna())
            if not eq.all():
                bad.append(f"{c}: {int((~eq).sum())} cells")
    print("reproduction of real_table.csv:", "identical" if not bad else bad, f"({committed.size} cells)")
    return not bad


def run(procs: int) -> None:
    from simrel.experiments.run_reference import pool_map

    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = [(s, d) for s in SYMBOLS for d in DAYS]
    t_all = time.perf_counter()
    path = RAW / "days.pkl"
    if path.exists():
        res = pickle.load(open(path, "rb"))
    else:
        res = pool_map(day_job, jobs, procs, "stock-days")
        pickle.dump(res, open(path, "wb"))
    res = sorted(res, key=lambda r: (SYMBOLS.index(r["symbol"]), r["day"]))
    by = {s: [r for r in res if r["symbol"] == s] for s in SYMBOLS}

    # gate on the horizon sweep's real rows and on A's 30 s summary (the full table gate is the 'reproduce' command)
    qty = {s: {v: RV.parent_qty([r["segs"][v] for r in by[s]]) for v in VARIANTS} for s in SYMBOLS}
    committed = pd.read_csv(R.OUT / "real_table.csv", float_precision="round_trip")
    for s in SYMBOLS:
        assert qty[s]["A"] == int(committed[(committed["family"] == s) & (committed["unit"] == "8 days")]["qty"].iloc[0])

    # 30 s: per-variant table with the committed check's describe() (rng 1 across stocks, as committed), by-day rows
    rows, day_rows, gaps = [], [], {}
    for v in VARIANTS + ["C_qA"]:
        rng = np.random.default_rng(1)
        for s in SYMBOLS:
            src = "C" if v == "C_qA" else v
            q = qty[s]["A"] if v == "C_qA" else qty[s][src]
            ss = [r["segs"][src] for r in by[s]]
            g = [RV.window_gaps(x, q) for x in ss]
            gaps[(s, v)] = g
            row = {"symbol": s, "variant": v, "kind": "variant", "qty": q, "grid_points_missing": sum(x["n_missing"] for x in ss)}
            row.update(R.describe(ss, g, None, rng))
            row.update(RV.context(ss))
            rows.append(row)
            for r, x, gg in zip(by[s], ss, g):
                day_rows.append({"symbol": s, "day": r["day"], "variant": v, "qty": q, "grid_points_missing": x["n_missing"], **R.stats_of([x], [gg]),
                                 "S4_share_p6_cheaper": float((gg["s4"] < 0).mean()), "n_windows": len(gg["s4"]), "volume": x["volume"],
                                 **RV.context([x])})
    summary = pd.DataFrame(rows)
    # A against the committed table: every shared statistic must be identical
    a = summary[summary["variant"] == "A"].set_index("symbol")
    c8 = committed[committed["unit"] == "8 days"].set_index("family")
    shared = [c for c in c8.columns if c in a.columns and c not in ("side", "family", "unit")]
    mism = [(s, c) for s in SYMBOLS for c in shared if not (a.loc[s, c] == c8.loc[s, c] or (pd.isna(a.loc[s, c]) and pd.isna(c8.loc[s, c])))]
    print("A (30 s) against committed real_table.csv:", "identical" if not mism else mism, f"({len(shared)} statistics x 3 stocks)")
    if mism:
        raise SystemExit("A does not reproduce the committed reversal check; stopping")

    # paired differences at 30 s
    rng = np.random.default_rng(SEED_PAIRED)
    diff_rows = []
    for s in SYMBOLS:
        per = {}
        for v in VARIANTS:
            ss = [r["segs"][v] for r in by[s]]
            per[v] = (np.array([sums_of(x) for x in ss]), np.array([g["s4"].sum() for g in gaps[(s, v)]]), np.array([len(g["s4"]) for g in gaps[(s, v)]], float))
        bs = paired(per, rng, len(by[s]))
        pt = {v: (RV.s3_slope([r["segs"][v] for r in by[s]]), float(np.concatenate([g["s4"] for g in gaps[(s, v)]]).mean())) for v in VARIANTS}
        for a_, b_ in DIFFS:
            k = f"{a_}-{b_}"
            lo3, hi3 = _ci(bs[k]["S3"])
            lo4, hi4 = _ci(bs[k]["S4"])
            diff_rows.append({"symbol": s, "variant": k, "kind": "paired difference", "S3_slope": pt[a_][0] - pt[b_][0], "S3_slope_lo": lo3, "S3_slope_hi": hi3,
                              "S4": pt[a_][1] - pt[b_][1], "S4_lo": lo4, "S4_hi": hi4,
                              "S3_within_bound": bool(-BOUND_S3 <= lo3 and hi3 <= BOUND_S3), "S4_within_bound": bool(-BOUND_S4 <= lo4 and hi4 <= BOUND_S4)})
    summary = pd.concat([summary, pd.DataFrame(diff_rows)], ignore_index=True)
    # mid agreement
    for s in SYMBOLS:
        m = [r["mid"] for r in by[s]]
        n = sum(x["grid_points"] for x in m)
        idx = summary.index[(summary["symbol"] == s) & (summary["variant"] == "C")][0]
        summary.loc[idx, "mid_share_equal_itch"] = sum(x["equal"] for x in m) / n
        summary.loc[idx, "mid_mean_abs_diff_bp"] = sum(x["abs_diff_bp_sum"] for x in m) / n
    summary.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(day_rows).to_csv(OUT / "by_day.csv", index=False)

    # Lee-Ready
    lr = pd.DataFrame([r["lee_ready"] for r in res])
    tot = lr.groupby("symbol", sort=False).sum(numeric_only=True).reset_index()
    tot["day"] = "8 days"
    tot["abs_dt_us_median"] = lr.groupby("symbol", sort=False)["abs_dt_us_median"].median().values
    lr = pd.concat([tot, lr], ignore_index=True)
    lr["match_rate_taq"] = lr["matched_trades"] / lr["taq_nasdaq_trades"]
    lr["match_rate_taq_shares"] = lr["matched_shares"] / lr["taq_nasdaq_shares"]
    lr["match_rate_itch"] = lr["itch_executions_matched"] / lr["itch_executions"]
    lr["accuracy"] = lr["correct"] / lr["matched_trades"]
    lr["accuracy_shares"] = lr["correct_shares"] / lr["matched_shares"]
    lr["accuracy_quote_rule"] = lr["quote_rule_correct"] / lr["quote_rule_n"]
    lr["accuracy_tick_test"] = lr["tick_test_correct"] / lr["tick_test_n"]
    lr["share_tick_test"] = lr["tick_test_n"] / lr["matched_trades"]
    lr["share_unsigned"] = lr["unsigned"] / lr["matched_trades"]
    lr["wrds_cross_check"] = "not available: taqmsec.wct_YYYYMMDD has no trade-direction column"
    lr.to_csv(OUT / "lee_ready.csv", index=False)
    pd.DataFrame([r["filters"] for r in res]).to_csv(OUT / "filters.csv", index=False)

    # horizons (descriptive)
    hpath = RAW / "horizons.pkl"
    if hpath.exists():
        hz = pickle.load(open(hpath, "rb"))
    else:
        hjobs = [(r["symbol"], r["day"], v, r["inputs"][v], qty[r["symbol"]][v]) for r in res for v in VARIANTS]
        hjobs += [(r["symbol"], r["day"], "C_qA", r["inputs"]["C"], qty[r["symbol"]]["A"]) for r in res]
        hz = pool_map(horizon_job, hjobs, procs, "horizons")
        pickle.dump(hz, open(hpath, "wb"))
    hcom = pd.read_csv(R.OUT / "horizons.csv", float_precision="round_trip")
    rng = np.random.default_rng(SEED_PAIRED + 1)
    hrows, hmism = [], []
    for s in SYMBOLS:
        for h in HORIZONS:
            seg = {v: [x[h] for x in sorted([x for x in hz if x["symbol"] == s and x["variant"] == v], key=lambda x: x["day"])] for v in VARIANTS + ["C_qA"]}
            pt = {}
            for v, ss in seg.items():
                pt[v] = {"S2": RV.s2(ss), "S3": RV.s3(ss, "s3_x")[0], **{f"S4_lot{lot}": float(np.concatenate([x[f"gap_{lot}"] for x in ss]).mean()) for lot in LOTS}}
            ref = hcom[(hcom["side"] == "real") & (hcom["unit"] == s) & (hcom["horizon_s"] == h)].iloc[0]
            for mine, theirs in (("S2", "S2"), ("S3", "S3_both"), ("S4_lot100", "S4_lot100_both"), ("S4_lot1", "S4_lot1_both")):
                if pt["A"][mine] != ref[theirs]:
                    hmism.append((s, h, mine, pt["A"][mine], ref[theirs]))
            draws = {k: [] for k in ("S3", "S4_lot100", "S4_lot1")}
            n = len(seg["A"])
            sums = {v: np.array([x["sums"] for x in seg[v]]) for v in ("A", "C")}
            gs = {(v, lot): (np.array([x[f"gap_{lot}"].sum() for x in seg[v]]), np.array([len(x[f"gap_{lot}"]) for x in seg[v]], float)) for v in ("A", "C") for lot in LOTS}
            for _ in range(N_BOOT):
                pick = rng.choice(np.arange(n), n)
                draws["S3"].append(_slope(sums["C"][pick].sum(0)) - _slope(sums["A"][pick].sum(0)))
                for lot in LOTS:
                    c, a_ = gs[("C", lot)], gs[("A", lot)]
                    draws[f"S4_lot{lot}"].append(c[0][pick].sum() / c[1][pick].sum() - a_[0][pick].sum() / a_[1][pick].sum())
            row = {"symbol": s, "horizon_s": h}
            for v in VARIANTS + ["C_qA"]:
                for k, x in pt[v].items():
                    row[f"{k}_{v}"] = x
            for k in draws:
                row[f"{k}_C-A"] = pt["C"][k] - pt["A"][k]
                row[f"{k}_C-A_lo"], row[f"{k}_C-A_hi"] = _ci(draws[k])
            hrows.append(row)
    print("A horizons against committed horizons.csv:", "identical" if not hmism else hmism)
    if hmism:
        raise SystemExit("A does not reproduce the committed horizon sweep; stopping")
    pd.DataFrame(hrows).to_csv(OUT / "horizons.csv", index=False)

    # scale
    log = pd.read_csv(TAQ / "download_log.csv")
    dl = log.pivot_table(index=["symbol", "day"], columns="table", values=["rows", "bytes", "seconds"], aggfunc="last")
    dl.columns = [f"{a}_{b}" for a, b in dl.columns]
    dl = dl.reset_index()
    proc = pd.DataFrame([{"symbol": r["symbol"], "day": r["day"], "processing_s_C": r["sec_C_taq_processing"], "processing_s_A_itch": r["sec_A"]} for r in res])
    sc = dl.merge(proc, on=["symbol", "day"])
    sc["download_s"] = sc["seconds_trades"] + sc["seconds_nbbo"]
    sc["bytes_total"] = sc["bytes_trades"] + sc["bytes_nbbo"]
    n = 500 * 250
    ext = {"symbol": "extrapolated 500 x 250", "day": f"{n} stock-days"}
    for c in ("rows_trades", "rows_nbbo", "bytes_trades", "bytes_nbbo", "bytes_total", "download_s", "processing_s_C", "processing_s_A_itch"):
        ext[c] = float(sc[c].mean() * n)
    med = {"symbol": "extrapolated 500 x 250 (median stock-day)", "day": f"{n} stock-days"}
    for c in ("rows_trades", "rows_nbbo", "bytes_total", "download_s", "processing_s_C"):
        med[c] = float(sc[c].median() * n)
    sc = pd.concat([sc, pd.DataFrame([ext, med])], ignore_index=True)
    sc.to_csv(OUT / "scale.csv", index=False)
    print(f"run done in {time.perf_counter() - t_all:.0f} s")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    if cmd == "reproduce":
        sys.exit(0 if reproduce(procs) else 4)
    run(procs)
