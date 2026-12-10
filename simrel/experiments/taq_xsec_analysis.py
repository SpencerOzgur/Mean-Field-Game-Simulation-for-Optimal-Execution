"""
TAQ cross-section of order-flow continuation, 2019: the single pre-registered analysis
(simrel/reports/taq_xsec_plan.md, with simrel/reports/taq_xsec_addendum1.md). Project environment
(numpy, pandas, pyarrow, matplotlib; PYTHONPATH = repository root).

    python simrel/experiments/taq_xsec_analysis.py run [procs]        the single run on data/taq_xsec/days (guarded)
    python simrel/experiments/taq_xsec_analysis.py dryrun             guard and job list only (no stock-day is read)
    python simrel/experiments/taq_xsec_analysis.py synthetic [procs]  planted-continuation check (scratch folder)
    python simrel/experiments/taq_xsec_analysis.py reproduce [procs]  the 24 TAQ-check stock-days vs taq_check.md s. 8

Guard: `run` refuses to start unless data/taq_xsec/PULL_COMPLETE exists and neither ANALYSIS_STARTED nor ANALYSIS_DONE
does. It writes ANALYSIS_STARTED before reading any stock-day and ANALYSIS_DONE after writing its outputs, so it runs
once. Outputs: per-stock statistics and aggregate tables (results/simrel/goal2/taq_xsec/), figures, and
simrel/reports/taq_xsec.md. Stock-day inputs of the regressions go to data/taq_xsec/ (git-ignored), never to results.

Inputs per stock-day: data/taq_xsec/days/<permno>_<YYYYMMDD>.parquet (taq_xsec_pull.py): 4,321 rows, grid point i at
09:45 + 5 i s, with the valid NBBO (qb, qa), the invalid-quote flag, and for bin i < 4320 and variant v in c, f, d the
trades n_v, signed-trade shares vs_v, signed shares sv_v and dollar volume dv_v.

Everything goes through simrel/metrics/reversal.py unchanged:
- prices in 1e-4 dollar units (as the TAQ check: round(price x 10,000)), tick = 100 units = $0.01;
- each 5 s bin enters as two trades at the bin's start, buys (vs + sv) / 2 and sells -(vs - sv) / 2, so bin_flows gives
  the bins of the raw signed trades: volume = shares of signed trades, signed = signed shares (plan section 5);
- segment_summary at 5, 10, 30, 60, 120 s; S3 as pooled slope; S4 from backtest, sell, combined signal, own_flow=False,
  lot 1; Q = parent_qty over the stock's valid days at 30 s, per variant, used at every horizon.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from simrel.metrics import reversal as RV  # noqa: E402

DATA = ROOT / "data" / "taq_xsec"
DAYS_DIR = DATA / "days"
OUT = ROOT / "results" / "simrel" / "goal2" / "taq_xsec"
REPORT = ROOT / "simrel" / "reports" / "taq_xsec.md"
HORIZONS_CSV = ROOT / "results" / "simrel" / "goal2" / "reversal_check" / "horizons.csv"
SIM_PASSIVE = ROOT / "results" / "simrel" / "goal2" / "reversal_check" / "raw" / "sim_passive.pkl"
MARKETS_JSON = ROOT / "results" / "simrel" / "goal2" / "reversal_check" / "markets.json"
MECH_CSV = ROOT / "results" / "simrel" / "goal2" / "addendum9" / "mechanism_validation.csv"

HORIZONS = [5, 10, 30, 60, 120]
H0 = 30
VARIANTS = {"C-filtered": "f", "D": "d"}
TICK_U = 100.0  # $0.01 in 1e-4 dollar units
N_GRID, N_BIN5 = 4321, 4320
SEED, N_BOOT = 20261129, 2000
MIN_TRADES, MAX_BAD, MIN_DAYS = 50, 0.05, 100
LAGS5, LAGS30 = [1, 2, 5, 10, 20, 50], [1, 2, 5, 10]
N_HALF = 12
FAMILIES = ["agent-mix", "latent", "queue-reactive"]
FAM_CODE = {"qr": "queue-reactive", "am": "agent-mix", "latent": "latent"}
Z = 1.959963984540054
REASONS = ["no link", "pull failed after all retries", "fewer than 50 trades", "invalid NBBO at more than 5% of grid points"]


# ====================================================================== stock-day level
def read_day(path: Path) -> pd.DataFrame:
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pandas(ignore_metadata=True)


def to_units(p) -> np.ndarray:
    p = np.asarray(p, float)
    return np.where(np.isfinite(p), np.round(p * 1e4), np.nan)


def day_inputs(df: pd.DataFrame, v: str) -> dict:
    bid, ask = to_units(df["qb"].to_numpy()), to_units(df["qa"].to_numpy())
    vs = df[f"vs_{v}"].to_numpy(np.float64)[:N_BIN5]
    sv = df[f"sv_{v}"].to_numpy(np.float64)[:N_BIN5]
    t = np.arange(N_BIN5) * 5.0
    tr = np.r_[np.c_[t, (vs + sv) / 2.0], np.c_[t, -(vs - sv) / 2.0]]
    tr = tr[tr[:, 1] != 0]
    return {"bid": bid, "ask": ask, "trades": tr, "sv": sv, "n_trades": int(df[f"n_{v}"].to_numpy()[:N_BIN5].sum()),
            "bad_share": float(df["bad"].to_numpy(bool).mean()), "dollar_volume": float(df[f"dv_{v}"].to_numpy()[:N_BIN5].sum())}


def grid_mid(bid, ask) -> np.ndarray:
    mid = 0.5 * (bid + ask)
    return np.where(np.isfinite(mid) & (ask - bid > 0), mid, np.nan)


def realized_vol_bp(mid: np.ndarray) -> float:
    """sqrt of the sum of squared 5-minute log changes of the grid mid (72 intervals), bp; missing pairs skipped."""
    m = mid[::60]
    r = np.diff(np.log(m))
    return float(np.sqrt(np.nansum(r * r)) * 1e4)


def s3_index(bid, ask, trades, h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The S3 regressor, response (bp) and the index j of the return bin, recomputed exactly as segment_summary does
    (its arrays carry no index); the caller asserts equality with segment_summary's own arrays."""
    k = int(round(h / RV.GRID_S))
    mid = grid_mid(bid, ask)
    m = mid[::k]
    d = np.diff(m)
    n_bins = len(d)
    vol, signed = RV.bin_flows(trades, n_bins, h)
    x = RV.sell_signal(vol[:-1], signed[:-1], d[:-1])
    y = d[1:] / m[1:-1] * 1e4
    good = np.isfinite(x) & np.isfinite(y)
    j = np.arange(1, n_bins)
    return x[good], y[good], j[good]


def window_index(bid, ask, h: float) -> np.ndarray:
    """Index w of the windows segment_summary keeps (all decision mids finite)."""
    k, n = int(round(h / RV.GRID_S)), int(round(RV.WINDOW_S / h))
    m = grid_mid(bid, ask)[::k]
    n_bins = len(m) - 1
    return np.array([w for w in range(n_bins // n) if np.isfinite(m[w * n:(w + 1) * n]).all()], int)


def sums5(x, y) -> np.ndarray:
    x, y = np.asarray(x, float), np.asarray(y, float)
    return np.array([len(x), x.sum(), y.sum(), (x * x).sum(), (x * y).sum()])


def slope(s) -> np.ndarray:
    """OLS slope from regression sums (n, sx, sy, sxx, sxy), vectorised over leading axes (as taq_check._slope)."""
    s = np.asarray(s, float)
    n, sx, sy, sxx, sxy = (s[..., i] for i in range(5))
    with np.errstate(divide="ignore", invalid="ignore"):
        den = sxx - sx * sx / n
        return np.where(den > 0, (sxy - sx * sy / n) / den, np.nan)


def persistence_sums(eps: np.ndarray, mid_t: np.ndarray, lags) -> dict:
    """Addendum 1, section 3: numerators and counts of the sign autocorrelation C(l) and the response R(l) (ticks).
    eps has one entry per bin, mid_t one per grid point (len(eps) + 1), in ticks, NaN where invalid."""
    nb = len(eps)
    out = {"c_num": [], "c_cnt": [], "r_num": [], "r_cnt": []}
    nz = eps != 0
    mv = np.isfinite(mid_t)
    for l in lags:
        a, b = eps[:nb - l], eps[l:]
        out["c_num"].append(float((a * b).sum()))
        out["c_cnt"].append(float((nz[:nb - l] & nz[l:]).sum()))
        t = np.arange(0, nb + 1 - l)
        t = t[t < nb]
        ok = nz[t] & mv[t] & mv[t + l]
        dm = np.where(ok, mid_t[np.minimum(t + l, nb)] - mid_t[t], 0.0)
        out["r_num"].append(float((eps[t] * dm)[ok].sum()))
        out["r_cnt"].append(float(ok.sum()))
    return {k: np.array(v) for k, v in out.items()}


def window_sums(eps_w: np.ndarray, mid_w: np.ndarray, lags) -> dict:
    """Addendum 2: pairs within 600 s windows. eps_w (W x 19): signs of local slices 0..18 (NaN = unknown); mid_w (W x 20):
    decision mids (ticks, NaN = invalid). C(l) pairs j + l <= 18; R(l) pairs j <= 18, j + l <= 19."""
    out = {"c_num": [], "c_cnt": [], "r_num": [], "r_cnt": []}
    known = np.isfinite(eps_w)
    e = np.where(known, eps_w, 0.0)
    nz = known & (e != 0)
    mv = np.isfinite(mid_w)
    for l in lags:
        a, b = slice(0, 19 - l), slice(l, 19)
        ok = nz[:, a] & nz[:, b]
        out["c_num"].append(float((e[:, a] * e[:, b])[ok].sum()))
        out["c_cnt"].append(float(ok.sum()))
        j = np.arange(0, min(19, 20 - l))
        okr = nz[:, j] & mv[:, j] & mv[:, j + l]
        dm = np.where(okr, mid_w[:, j + l] - mid_w[:, j], 0.0)
        out["r_num"].append(float((e[:, j] * dm)[okr].sum()))
        out["r_cnt"].append(float(okr.sum()))
    return {k: np.array(v) for k, v in out.items()}


def day_pass1(inp: dict) -> dict:
    """Summaries at every horizon and the stock-day context (no backtests: those need the stock's Q)."""
    bid, ask, tr = inp["bid"], inp["ask"], inp["trades"]
    mid = grid_mid(bid, ask)
    out = {"segs": {}, "s3": {}}
    for h in HORIZONS:
        seg = RV.segment_summary(bid, ask, tr, TICK_U, bin_s=float(h))
        x, y, j = s3_index(bid, ask, tr, float(h))
        assert np.array_equal(x.astype(np.float32), seg["s3_x"]) and np.array_equal(y.astype(np.float32), seg["s3_y"])
        wi = window_index(bid, ask, float(h))
        assert len(wi) == len(seg["windows"])
        out["segs"][h] = seg
        out["s3"][h] = (seg["s3_x"].astype(float), seg["s3_y"].astype(float), j, wi)
    seg30 = out["segs"][H0]
    tick_bp = TICK_U / seg30["mean_mid"] * 1e4 if np.isfinite(seg30["mean_mid"]) and seg30["mean_mid"] > 0 else np.nan
    out["ctx"] = {"tick_bp": tick_bp, "spread_ticks": seg30["spread_sum"] / seg30["spread_n"] / TICK_U if seg30["spread_n"] else np.nan,
                  "dollar_volume": inp["dollar_volume"], "rv_bp": realized_vol_bp(mid), "n_trades": inp["n_trades"],
                  "bad_share": inp["bad_share"]}
    eps5 = np.sign(inp["sv"])
    mt = mid / TICK_U
    sv30 = inp["sv"].reshape(N_BIN5 // 6, 6).sum(1)
    out["add5"] = persistence_sums(eps5, mt, LAGS5)
    out["add30"] = persistence_sums(np.sign(sv30), mt[::6], LAGS30)
    out["add30w"] = window_sums(np.sign(sv30).reshape(36, 20)[:, :19], mt[::6][:720].reshape(36, 20), LAGS30)
    return out


def day_pass2(p1: dict, qty: int) -> dict:
    """Per horizon: S3 sums (bp and ticks), S4 window gaps (bp and ticks); 30 s by half-hour."""
    tick_bp = p1["ctx"]["tick_bp"]
    res = {}
    for h in HORIZONS:
        seg = p1["segs"][h]
        x, y, j, wi = p1["s3"][h]
        yt = y / tick_bp
        g = np.array([(lambda r: r["p6"] - r["twap"])(RV.backtest(w["mid"], w["vol"], w["signed"], qty, "sell", False, w["bid"], w["ask"], lot=1))
                      for w in seg["windows"]], float)
        res[h] = {"s3_bp": sums5(x, y), "s3_t": sums5(x, yt), "g_bp": float(g.sum()), "g_t": float((g / tick_bp).sum()), "g_n": len(g)}
        if h == H0:
            half_bin = (j * h) // 1800
            res["half_s3"] = np.array([sums5(x[half_bin == k], yt[half_bin == k]) for k in range(N_HALF)])
            hw = wi // 3
            gt = g / tick_bp
            res["half_g"] = np.array([[gt[hw == k].sum(), (hw == k).sum()] for k in range(N_HALF)], float)
    return res


# ====================================================================== stock level
def boot_idx(permno: int, n: int) -> np.ndarray:
    """Day draws of the primary quantity (plan section 7): default_rng([20261129, permno]), 2,000 resamples."""
    return np.random.default_rng([SEED, int(permno)]).integers(0, n, size=(N_BOOT, n))


def pct(v) -> tuple[float, float]:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return np.nan, np.nan
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def ratio_draws(num, cnt, idx):
    with np.errstate(divide="ignore", invalid="ignore"):
        return num[idx].sum(1) / cnt[idx].sum(1)


def day_status(days: list, v: str) -> tuple[list, list]:
    """Apply the plan's stock-day rules for variant v. days: dicts with day, status, path. Returns the valid days (with
    their inputs) and one drop record per dropped stock-day (first failing reason in the plan's order)."""
    valid, drops = [], []
    for d in days:
        if d["status"] != "file":
            drops.append({"day": d["day"], "reason": d["status"]})
            continue
        inp = day_inputs(d["df"], v)
        r = []
        if inp["n_trades"] < MIN_TRADES:
            r.append(REASONS[2])
        if inp["bad_share"] > MAX_BAD:
            r.append(REASONS[3])
        if r:
            drops.append({"day": d["day"], "reason": r[0], "all_reasons": "; ".join(r), "n_trades": inp["n_trades"], "bad_share": inp["bad_share"]})
        else:
            valid.append((d["day"], inp))
    return valid, drops


def stock_job(args) -> dict:
    """Everything for one stock and both variants. args = (permno, days) or (permno, days, opts); opts may set
    min_days and qty ({variant: Q}) for the reproduction check only."""
    warnings.filterwarnings("ignore")
    permno, days = args[0], args[1]
    opts = args[2] if len(args) > 2 else {}
    min_days = opts.get("min_days", MIN_DAYS)
    for d in days:
        if d["status"] == "file":
            d["df"] = read_day(Path(d["path"]))
    out = {"permno": permno, "variants": {}}
    for vname, v in VARIANTS.items():
        valid, drops = day_status(days, v)
        rec = {"drops": drops, "n_valid": len(valid), "retained": len(valid) >= min_days}
        if not rec["retained"]:
            out["variants"][vname] = rec
            continue
        p1 = [day_pass1(inp) for _, inp in valid]
        qty = opts["qty"][vname] if "qty" in opts else RV.parent_qty([p["segs"][H0] for p in p1])
        p2 = [day_pass2(p, qty) for p in p1]
        n = len(valid)
        idx = boot_idx(permno, n)
        rec.update({"qty": qty, "days": [d for d, _ in valid]})
        ctx = pd.DataFrame([p["ctx"] for p in p1])
        rec["ctx_days"] = ctx
        st = {}
        for h in HORIZONS:
            S3b = np.array([q[h]["s3_bp"] for q in p2])
            S3t = np.array([q[h]["s3_t"] for q in p2])
            gb = np.array([q[h]["g_bp"] for q in p2])
            gt = np.array([q[h]["g_t"] for q in p2])
            gn = np.array([q[h]["g_n"] for q in p2], float)
            st[f"S3_{h}_bp"] = float(slope(S3b.sum(0)))
            st[f"S3_{h}_t"] = float(slope(S3t.sum(0)))
            with np.errstate(divide="ignore", invalid="ignore"):
                st[f"S4_{h}_bp"] = float(gb.sum() / gn.sum()) if gn.sum() else np.nan
                st[f"S4_{h}_t"] = float(gt.sum() / gn.sum()) if gn.sum() else np.nan
            d3t, d3b = slope(S3t[idx].sum(1)), slope(S3b[idx].sum(1))
            d4t, d4b = ratio_draws(gt, gn, idx), ratio_draws(gb, gn, idx)
            for name, dr in ((f"S3_{h}_t", d3t), (f"S3_{h}_bp", d3b), (f"S4_{h}_t", d4t), (f"S4_{h}_bp", d4b)):
                st[name + "_lo"], st[name + "_hi"] = pct(dr)
            st[f"n_windows_{h}"] = int(gn.sum())
            if h == H0:
                fin = d4t[np.isfinite(d4t)]
                st["p_S4_30_lt0"] = float((1 + (fin >= 0).sum()) / (N_BOOT + 1))
                st["n_boot_nan_S4_30"] = int(N_BOOT - len(fin))
                rec["day_rows"] = pd.DataFrame({"day": rec["days"], "S4_30_t": np.where(gn > 0, gt / np.where(gn > 0, gn, 1), np.nan),
                                                "S3_30_t": slope(S3t), "n_windows": gn})
        hs = np.array([q["half_s3"] for q in p2]).sum(0)
        hg = np.array([q["half_g"] for q in p2]).sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            rec["half"] = pd.DataFrame({"half": np.arange(N_HALF), "S3_t": slope(hs), "S4_t": hg[:, 0] / hg[:, 1], "n_windows": hg[:, 1]})
        # addendum 1
        ad = {}
        for tag, lags, key in (("5s", LAGS5, "add5"), ("30s", LAGS30, "add30"), ("30sw", LAGS30, "add30w")):
            A = {k: np.array([p[key][k] for p in p1]) for k in ("c_num", "c_cnt", "r_num", "r_cnt")}
            for i, l in enumerate(lags):
                for stat, nk, ck in (("C", "c_num", "c_cnt"), ("R", "r_num", "r_cnt")):
                    num, cnt = A[nk][:, i], A[ck][:, i]
                    ad[f"{stat}{l}_{tag}"] = float(num.sum() / cnt.sum()) if cnt.sum() else np.nan
                    ad[f"{stat}{l}_{tag}_lo"], ad[f"{stat}{l}_{tag}_hi"] = pct(ratio_draws(num, cnt, idx))
            top, one = lags.index(20 if tag == "5s" else 10), 0
            r1 = ratio_draws(A["r_num"][:, one], A["r_cnt"][:, one], idx)
            rt = ratio_draws(A["r_num"][:, top], A["r_cnt"][:, top], idx)
            with np.errstate(divide="ignore", invalid="ignore"):
                dr = np.where(r1 != 0, rt / r1, np.nan)
            key_r = "R20_R1_5s" if tag == "5s" else f"R10_R1_{tag}"
            num_top, num_one = ad[f"R{lags[top]}_{tag}"], ad[f"R1_{tag}"]
            ad[key_r] = float(num_top / num_one) if num_one not in (0.0,) and np.isfinite(num_one) else np.nan
            ad[key_r + "_lo"], ad[key_r + "_hi"] = pct(dr)
            ad[key_r + "_n_nan"] = int((~np.isfinite(dr)).sum())
        rec["stats"] = st
        rec["add"] = ad
        rec["context"] = {"tick_bp": float(ctx["tick_bp"].mean()), "spread_ticks": float(ctx["spread_ticks"].mean()),
                          "dollar_volume_mean": float(ctx["dollar_volume"].mean()), "rv_bp_mean": float(ctx["rv_bp"].mean()),
                          "trades_mean": float(ctx["n_trades"].mean())}
        out["variants"][vname] = rec
    for d in days:
        d.pop("df", None)
    return out


# ====================================================================== cross-section helpers
def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / den
    hw = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return c - hw, c + hw


def ols_2way(y: np.ndarray, X: np.ndarray, g1: np.ndarray, g2: np.ndarray) -> dict:
    """OLS with standard errors clustered by g1 and g2 (Cameron, Gelbach and Miller 2011):
    V = V_g1 + V_g2 - V_g1g2, each with the factor G/(G-1) (N-1)/(N-K); g1 x g2 cells are single observations here,
    so V_g1g2 is the heteroskedasticity-robust term. Negative eigenvalues of V are set to zero (CGM section 2.3)."""
    n, k = X.shape
    B = np.linalg.inv(X.T @ X)
    b = B @ X.T @ y
    u = y - X @ b

    def vc(g):
        codes, inv = np.unique(g, return_inverse=True)
        G = len(codes)
        S = np.zeros((G, k))
        np.add.at(S, inv, X * u[:, None])
        return G / (G - 1) * (n - 1) / (n - k) * B @ (S.T @ S) @ B, G

    V1, G1 = vc(g1)
    V2, G2 = vc(g2)
    V12, _ = vc(np.char.add(np.char.add(g1.astype(str), "|"), g2.astype(str)))
    V = V1 + V2 - V12
    w, Q = np.linalg.eigh(V)
    clipped = int((w < 0).sum())
    V = Q @ np.diag(np.clip(w, 0, None)) @ Q.T
    se = np.sqrt(np.diag(V))
    return {"b": b, "se": se, "t": b / se, "n": n, "G1": G1, "G2": G2, "eig_clipped": clipped,
            "r2": float(1 - (u @ u) / ((y - y.mean()) @ (y - y.mean())))}


def bh(p: np.ndarray, q: float = 0.05) -> np.ndarray:
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    ok = p[order] <= q * np.arange(1, m + 1) / m
    flag = np.zeros(m, bool)
    if ok.any():
        flag[order[:np.max(np.nonzero(ok)[0]) + 1]] = True
    return flag


def family_points(path: Path = HORIZONS_CSV) -> dict:
    """Simulated families' S4 at lot 1 in ticks, all horizons (horizons.csv, side = simulated)."""
    h = pd.read_csv(path, float_precision="round_trip")
    h = h[h["side"] == "simulated"]
    return {(r.unit, int(r.horizon_s)): float(r.S4_lot1_both_ticks) for r in h.itertuples()}


def sim_persistence(path: Path = SIM_PASSIVE, markets: Path = MARKETS_JSON) -> tuple[pd.DataFrame, dict]:
    """Simulated passive episodes, 30 s. Primary (addendum 2): pairs within each stored window, all episodes, suffix
    '_30sw'. Sensitivity (addendum 1 as written): one 30 s grid per complete episode, suffix '_30s'. Family values are
    ratios of sums; intervals resample markets, then episodes within each drawn market (2,000 draws;
    default_rng(20261129) for the primary, default_rng([20261129, 1]) for the sensitivity)."""
    segs = pickle.load(open(path, "rb"))
    fam = {k: FAM_CODE[v["family"]] for k, v in json.load(open(markets)).items()}
    n_dec = int(round(RV.WINDOW_S / RV.BIN_S))
    rows, info = [], {"episodes": len(segs), "complete_episodes": 0, "incomplete_by_market": {}}
    for s in segs:
        W = s["windows"]
        rec = {"market": s["market"], "family": fam[s["market"]], "seed": s["seed"]}
        ew = np.array([np.sign(np.asarray(w["signed"], float)[1:]) for w in W]).reshape(len(W), n_dec - 1)
        mw = np.array([np.asarray(w["mid"], float) / s["tick"] for w in W]).reshape(len(W), n_dec)
        ws = window_sums(ew, mw, LAGS30)
        for i, l in enumerate(LAGS30):
            for k in ws:
                rec[f"w_{k}{l}"] = ws[k][i]
        complete = len(W) == s["n_bins"] // n_dec
        rec["complete"] = complete
        if complete:
            info["complete_episodes"] += 1
            mid = np.concatenate([w["mid"] for w in W]).astype(float)
            sig = np.full(len(W) * n_dec, np.nan)
            for wi, w in enumerate(W):
                sig[wi * n_dec:wi * n_dec + n_dec - 1] = w["signed"][1:]  # slice k-1's flow seen at decision k
            known = np.isfinite(sig)
            eps = np.sign(np.where(known, sig, 0.0))
            mt = np.r_[mid / s["tick"], np.nan]  # the mid at the end of the last slice is not stored
            nb = len(eps)
            nz = (eps != 0) & known
            for l in LAGS30:
                a = np.arange(nb - l)
                okc = nz[a] & nz[a + l]
                rec[f"g_c_num{l}"], rec[f"g_c_cnt{l}"] = float((eps[a] * eps[a + l])[okc].sum()), float(okc.sum())
                t = np.arange(nb)
                t = t[t + l <= nb]
                okr = nz[t] & np.isfinite(mt[t]) & np.isfinite(mt[np.minimum(t + l, nb)])
                rec[f"g_r_num{l}"] = float((eps[t] * (mt[np.minimum(t + l, nb)] - mt[t]))[okr].sum())
                rec[f"g_r_cnt{l}"] = float(okr.sum())
        else:
            info["incomplete_by_market"][s["market"]] = info["incomplete_by_market"].get(s["market"], 0) + 1
        rows.append(rec)
    E = pd.DataFrame(rows)
    out = []
    for f in FAMILIES:
        r = {"family": f}
        for pre, suf, sub, seed in (("w_", "_30sw", E[E["family"] == f], SEED), ("g_", "_30s", E[(E["family"] == f) & E["complete"]], [SEED, 1])):
            e = sub.reset_index(drop=True)
            mk = sorted(e["market"].unique())
            r[f"markets{suf}"], r[f"episodes{suf}"] = len(mk), len(e)
            if not len(e):
                continue
            rng = np.random.default_rng(seed)
            by = {m: np.nonzero(e["market"].to_numpy() == m)[0] for m in mk}
            draws = [np.concatenate([rng.choice(by[m], len(by[m])) for m in rng.choice(mk, len(mk))]) for _ in range(N_BOOT)]
            for stat, nk, ck in (("C", "c_num", "c_cnt"), ("R", "r_num", "r_cnt")):
                for l in LAGS30:
                    num, cnt = e[f"{pre}{nk}{l}"].to_numpy(), e[f"{pre}{ck}{l}"].to_numpy()
                    r[f"{stat}{l}{suf}"] = float(num.sum() / cnt.sum())
                    r[f"{stat}{l}{suf}_lo"], r[f"{stat}{l}{suf}_hi"] = pct([num[p].sum() / cnt[p].sum() for p in draws])
            rn1, rc1 = e[f"{pre}r_num1"].to_numpy(), e[f"{pre}r_cnt1"].to_numpy()
            rn10, rc10 = e[f"{pre}r_num10"].to_numpy(), e[f"{pre}r_cnt10"].to_numpy()
            r[f"R10_R1{suf}"] = r[f"R10{suf}"] / r[f"R1{suf}"] if r[f"R1{suf}"] != 0 else np.nan
            r[f"R10_R1{suf}_lo"], r[f"R10_R1{suf}_hi"] = pct([(rn10[p].sum() / rc10[p].sum()) / (rn1[p].sum() / rc1[p].sum()) for p in draws])
        out.append(r)
    return pd.DataFrame(out), info


# ====================================================================== the analysis
def analyze(cfg: dict) -> dict:
    """cfg: days_dir, sample (permno, decile, ticker, mcap, linked), trade_days, unlinked {(permno, day)},
    failed {(permno, day): reason}, out_dir, report (path or None), figures (bool), procs, families (dict or None),
    sim (bool), stockday_out (path or None)."""
    t_start = time.time()
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = cfg["sample"].copy()
    days_dir = Path(cfg["days_dir"])
    jobs, completion = [], {"sample stocks": len(sample), "stocks with no TAQ link (dropped)": int((~sample["linked"]).sum())}
    n_file = n_unl = n_fail = n_missing = 0
    for r in sample[sample["linked"]].itertuples():
        dl = []
        for day in cfg["trade_days"]:
            key = (int(r.permno), day)
            if key in cfg["unlinked"]:
                dl.append({"day": day, "status": REASONS[0]})
                n_unl += 1
            elif key in cfg["failed"]:
                dl.append({"day": day, "status": REASONS[1]})
                n_fail += 1
            else:
                p = days_dir / f"{r.permno}_{day.replace('-', '')}.parquet"
                if not p.exists():
                    raise FileNotFoundError(f"{p}: neither on disk, unlinked nor a recorded permanent failure")
                dl.append({"day": day, "status": "file", "path": str(p)})
                n_file += 1
        jobs.append((int(r.permno), dl))
    completion.update({"linked stocks": len(jobs), "trading days": len(cfg["trade_days"]),
                       "stock-days of linked stocks": n_file + n_unl + n_fail, "stock-days with a file": n_file,
                       "stock-days without a link": n_unl, "stock-days with a permanent pull failure": n_fail})
    if cfg.get("dry_run"):
        return {"completion": completion, "jobs": len(jobs)}
    procs = int(cfg.get("procs", 1))
    if procs > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(procs) as pool:
            res = []
            for i, r in enumerate(pool.imap_unordered(stock_job, jobs, chunksize=1)):
                res.append(r)
                if (i + 1) % 25 == 0 or i + 1 == len(jobs):
                    print(f"{time.strftime('%H:%M:%S')} stocks {i + 1}/{len(jobs)} ({time.time() - t_start:.0f} s)", flush=True)
    else:
        res = [stock_job(j) for j in jobs]
    res = sorted(res, key=lambda r: r["permno"])
    meta = sample.set_index("permno")
    fams = cfg.get("families")
    tables = {"completion": completion}

    # ---- drops
    drow, srow, stock_rows, add_rows, half_rows, day_rows = [], [], [], [], [], []
    for r in res:
        dec = int(meta.loc[r["permno"], "decile"])
        for vname, rec in r["variants"].items():
            for d in rec["drops"]:
                drow.append({"variant": vname, "permno": r["permno"], "decile": dec, **d})
            base = {"variant": vname, "permno": r["permno"], "ticker": meta.loc[r["permno"], "ticker"], "decile": dec,
                    "mcap": float(meta.loc[r["permno"], "mcap"]), "n_valid_days": rec["n_valid"], "retained": rec["retained"]}
            if not rec["retained"]:
                srow.append({"variant": vname, "permno": r["permno"], "decile": dec, "reason": "fewer than 100 valid days",
                             "n_valid_days": rec["n_valid"]})
                stock_rows.append(base)
                continue
            stock_rows.append({**base, "qty": rec["qty"], **rec["context"], **rec["stats"]})
            add_rows.append({**base, **rec["context"], "S4_30_t": rec["stats"]["S4_30_t"], **rec["add"]})
            half_rows.append(rec["half"].assign(variant=vname, permno=r["permno"], decile=dec))
            dr = rec["day_rows"].merge(rec["ctx_days"].assign(day=rec["days"]), on="day")
            day_rows.append(dr.assign(variant=vname, permno=r["permno"], decile=dec, log_mcap=np.log(float(meta.loc[r["permno"], "mcap"]))))
    unl = sample[~sample["linked"]]
    for r in unl.itertuples():
        for vname in VARIANTS:
            srow.append({"variant": vname, "permno": int(r.permno), "decile": int(r.decile), "reason": "no TAQ link in 2019", "n_valid_days": 0})
    drops_days = pd.DataFrame(drow, columns=["variant", "permno", "decile", "day", "reason", "all_reasons", "n_trades", "bad_share"])
    drops_stocks = pd.DataFrame(srow, columns=["variant", "permno", "decile", "reason", "n_valid_days"])
    stocks = pd.DataFrame(stock_rows)
    add = pd.DataFrame(add_rows)
    half = pd.concat(half_rows, ignore_index=True) if half_rows else pd.DataFrame()
    sday = pd.concat(day_rows, ignore_index=True) if day_rows else pd.DataFrame()
    if cfg.get("stockday_out"):
        sday.to_parquet(cfg["stockday_out"], index=False)
    dd = drops_days.groupby(["variant", "reason"]).size().rename("stock_days").reset_index()
    ddd = drops_days.groupby(["variant", "reason", "decile"]).size().rename("stock_days").reset_index()
    ds = drops_stocks.groupby(["variant", "reason"]).size().rename("stocks").reset_index()
    dsd = drops_stocks.groupby(["variant", "reason", "decile"]).size().rename("stocks").reset_index()
    crit = []
    for vname in VARIANTS:  # each criterion on its own (a stock-day can meet several)
        x = drops_days[drops_days["variant"] == vname]
        for rs in REASONS[2:]:
            crit.append({"variant": vname, "criterion": rs, "stock_days_meeting_it": int(x["all_reasons"].fillna("").str.contains(rs, regex=False).sum())})
    tables.update({"drops_days": dd, "drops_days_decile": ddd, "drops_stocks": ds, "drops_stocks_decile": dsd,
                   "drop_criteria": pd.DataFrame(crit)})

    # ---- primary (section 7), both variants
    prim = []
    if fams:
        for vname in VARIANTS:
            s = stocks[(stocks["variant"] == vname) & (stocks["retained"])]
            for f in FAMILIES:
                pt = fams[(f, H0)]
                for grp, sub in [("all", s)] + [(f"decile {d}", s[s["decile"] == d]) for d in range(1, 11)]:
                    hi = sub["S4_30_t_hi"].to_numpy(float)
                    k = int((hi <= pt).sum())
                    lo_w, hi_w = wilson(k, len(sub))
                    prim.append({"variant": vname, "family": f, "family_point_ticks": pt, "group": grp, "n_stocks": len(sub), "k": k,
                                 "share": k / len(sub) if len(sub) else np.nan, "wilson_lo": lo_w, "wilson_hi": hi_w,
                                 "n_interval_nan": int((~np.isfinite(hi)).sum())})
    tables["primary"] = pd.DataFrame(prim)

    # ---- secondary: regressions
    regs = []
    names = ["const", "tick_bp", "spread_ticks", "log_dollar_volume", "rv_bp", "log_mcap"]
    for vname in VARIANTS:
        x = sday[sday["variant"] == vname].copy() if len(sday) else pd.DataFrame()
        if not len(x):
            continue
        with np.errstate(divide="ignore"):
            x["log_dollar_volume"] = np.log(x["dollar_volume"])
        for dep in ("S4_30_t", "S3_30_t"):
            z = x[np.isfinite(x[[dep] + names[1:]].to_numpy(float)).all(1)]
            X = np.c_[np.ones(len(z)), z[names[1:]].to_numpy(float)]
            o = ols_2way(z[dep].to_numpy(float), X, z["permno"].to_numpy(), z["day"].to_numpy())
            for i, nm in enumerate(names):
                regs.append({"variant": vname, "dependent": dep, "regressor": nm, "coef": o["b"][i], "se_2way": o["se"][i], "t": o["t"][i],
                             "n_obs": o["n"], "n_stocks": o["G1"], "n_days": o["G2"], "r2": o["r2"], "eig_clipped": o["eig_clipped"],
                             "n_excluded_nonfinite": int(len(x) - len(z))})
    tables["regressions"] = pd.DataFrame(regs)

    # ---- secondary: horizon profile, time of day, BH
    prof = []
    for vname in VARIANTS:
        s = stocks[(stocks["variant"] == vname) & (stocks["retained"])]
        for grp, sub in [("all", s)] + [(f"decile {d}", s[s["decile"] == d]) for d in range(1, 11)]:
            for h in HORIZONS:
                prof.append({"variant": vname, "group": grp, "horizon_s": h, "n_stocks": len(sub),
                             "S3_t_mean": float(sub[f"S3_{h}_t"].mean()), "S4_t_mean": float(sub[f"S4_{h}_t"].mean()),
                             "S3_t_median": float(sub[f"S3_{h}_t"].median()), "S4_t_median": float(sub[f"S4_{h}_t"].median()),
                             "family_agent-mix": fams.get(("agent-mix", h), np.nan) if fams else np.nan,
                             "family_latent": fams.get(("latent", h), np.nan) if fams else np.nan,
                             "family_queue-reactive": fams.get(("queue-reactive", h), np.nan) if fams else np.nan})
    tables["horizon_profile"] = pd.DataFrame(prof)
    tod = []
    if len(half):
        for vname in VARIANTS:
            hv = half[half["variant"] == vname]
            for grp, sub in [("all", hv)] + [(f"decile {d}", hv[hv["decile"] == d]) for d in range(1, 11)]:
                for k in range(N_HALF):
                    q = sub[sub["half"] == k]
                    tod.append({"variant": vname, "group": grp, "half_hour": k, "start": f"{9 + (45 + 30 * k) // 60:02d}:{(45 + 30 * k) % 60:02d}",
                                "n_stocks": int(q["S4_t"].notna().sum()), "S3_t_mean": float(q["S3_t"].mean()), "S4_t_mean": float(q["S4_t"].mean())})
    tables["time_of_day"] = pd.DataFrame(tod)
    stocks["bh_flag"] = False
    bhl = []
    for vname in VARIANTS:
        m = (stocks["variant"] == vname) & stocks["retained"]
        if m.sum():
            fl = bh(stocks.loc[m, "p_S4_30_lt0"].to_numpy())
            stocks.loc[m, "bh_flag"] = fl
            s = stocks[m & stocks["bh_flag"]]
            for r in s.itertuples():
                bhl.append({"variant": vname, "permno": r.permno, "ticker": r.ticker, "decile": r.decile, "tick_bp": r.tick_bp,
                            "spread_ticks": r.spread_ticks, "S4_30_t": r.S4_30_t, "S4_30_t_lo": r.S4_30_t_lo, "S4_30_t_hi": r.S4_30_t_hi,
                            "p": r.p_S4_30_lt0})
    tables["bh"] = pd.DataFrame(bhl, columns=["variant", "permno", "ticker", "decile", "tick_bp", "spread_ticks", "S4_30_t", "S4_30_t_lo", "S4_30_t_hi", "p"])
    tables["bh_counts"] = pd.DataFrame([{"variant": v, "retained": int(((stocks["variant"] == v) & stocks["retained"]).sum()),
                                         "flagged": int(((stocks["variant"] == v) & stocks["bh_flag"]).sum())} for v in VARIANTS])

    # ---- addendum 1
    asum, adec, asp = [], [], []
    for vname in VARIANTS:
        a = add[add["variant"] == vname] if len(add) else pd.DataFrame()
        if not len(a):
            continue
        cols = ([f"C{l}_5s" for l in LAGS5] + [f"R{l}_5s" for l in LAGS5] + ["R20_R1_5s"]
                + [f"{st}{l}_{tg}" for tg in ("30sw", "30s") for st in ("C", "R") for l in LAGS30] + ["R10_R1_30sw", "R10_R1_30s"])
        for c in cols:
            v = a[c].to_numpy(float)
            v = v[np.isfinite(v)]
            asum.append({"variant": vname, "statistic": c, "n_stocks": len(v), "p10": np.percentile(v, 10) if len(v) else np.nan,
                         "p25": np.percentile(v, 25) if len(v) else np.nan, "median": np.median(v) if len(v) else np.nan,
                         "p75": np.percentile(v, 75) if len(v) else np.nan, "p90": np.percentile(v, 90) if len(v) else np.nan})
        for grp, sub in [("all", a)] + [(f"decile {d}", a[a["decile"] == d]) for d in range(1, 11)]:
            k1, n1 = int((sub["R20_R1_5s"] > 1).sum()), int(sub["R20_R1_5s"].notna().sum())
            k2, n2 = int((sub["R20_R1_5s_hi"] < 1).sum()), int(sub["R20_R1_5s_hi"].notna().sum())
            row = {"variant": vname, "group": grp, "n_stocks": len(sub), "share_R20_R1_gt1": k1 / n1 if n1 else np.nan,
                   "share_R20_R1_gt1_lo": wilson(k1, n1)[0], "share_R20_R1_gt1_hi": wilson(k1, n1)[1], "n_R20_R1": n1,
                   "share_R20_R1_interval_below1": k2 / n2 if n2 else np.nan, "share_below1_lo": wilson(k2, n2)[0],
                   "share_below1_hi": wilson(k2, n2)[1], "n_R20_R1_interval": n2}
            for c in cols:
                row[f"median_{c}"] = float(sub[c].median())
            adec.append(row)
        for c in ("R20_R1_5s", "C1_5s"):
            z = a[["S4_30_t", c]].dropna()
            asp.append({"variant": vname, "x": c, "y": "S4_30_t", "spearman": float(z["S4_30_t"].rank().corr(z[c].rank())), "n_stocks": len(z)})
    tables["add_summary"] = pd.DataFrame(asum)
    tables["add_decile"] = pd.DataFrame(adec)
    tables["add_spearman"] = pd.DataFrame(asp)
    if cfg.get("sim", True) and SIM_PASSIVE.exists():
        simf, siminfo = sim_persistence()
        tables["add_families"] = simf
        tables["add_sim_info"] = siminfo
        pd.Series({k: str(v) for k, v in siminfo.items()}).to_csv(out_dir / "addendum1_sim_info.csv")
        comp = []
        for vname in VARIANTS:
            a = add[add["variant"] == vname] if len(add) else pd.DataFrame()
            for _, r in simf.iterrows():
                for tg, what in (("30sw", "primary: within-window pairs, both sides (addendum 2)"),
                                 ("30s", "sensitivity: all pairs in the day vs complete episodes (addendum 1)")):
                    for c in [f"C{l}_{tg}" for l in LAGS30] + [f"R{l}_{tg}" for l in LAGS30] + [f"R10_R1_{tg}"]:
                        fv = r.get(c, np.nan)
                        v = a[c].to_numpy(float) if len(a) else np.array([])
                        v = v[np.isfinite(v)]
                        comp.append({"variant": vname, "comparison": what, "family": r["family"], "statistic": c, "family_value": fv,
                                     "n_stocks": len(v), "share_stocks_below_family": float((v < fv).mean()) if len(v) and np.isfinite(fv) else np.nan})
        tables["add_compare"] = pd.DataFrame(comp)
    else:
        tables["add_families"] = pd.DataFrame()
        tables["add_sim_info"] = {"episodes": 0, "note": "sim_passive.pkl not found"}
        tables["add_compare"] = pd.DataFrame()
    tables["seconds"] = time.time() - t_start

    # ---- write
    stocks.to_csv(out_dir / "stocks.csv", index=False)
    add.to_csv(out_dir / "addendum1_stocks.csv", index=False)
    for name in ("primary", "regressions", "horizon_profile", "time_of_day", "bh", "bh_counts", "drops_days", "drops_days_decile",
                 "drops_stocks", "drops_stocks_decile", "drop_criteria", "add_summary", "add_decile", "add_spearman", "add_compare"):
        fn = {"add_summary": "addendum1_summary", "add_decile": "addendum1_decile", "add_spearman": "addendum1_spearman",
              "add_compare": "addendum1_compare"}.get(name, name)
        tables[name].to_csv(out_dir / f"{fn}.csv", index=False)
    tables["add_families"].to_csv(out_dir / "addendum1_families.csv", index=False)
    drops_stocks.to_csv(out_dir / "dropped_stocks.csv", index=False)
    pd.DataFrame([completion]).T.rename(columns={0: "count"}).to_csv(out_dir / "completion.csv")
    tables["stocks"], tables["add"], tables["sday"], tables["drops_days_all"] = stocks, add, sday, drops_days
    if cfg.get("figures"):
        figures(tables, fams, out_dir)
    if cfg.get("report"):
        write_report(tables, fams, cfg)
    return tables


# ====================================================================== figures
def figures(T: dict, fams: dict, out_dir: Path) -> None:
    sys.path.insert(0, str(ROOT / "simrel" / "reports"))
    import paper_style as ps
    stocks, add = T["stocks"], T["add"]
    # primary
    fig, axes = ps.figure(ps.FULL, 2.4, 1, 2, sharey=True)
    for ax, (vname, letter) in zip(axes, (("C-filtered", "a"), ("D", "b"))):
        s = stocks[(stocks["variant"] == vname) & stocks["retained"]]["S4_30_t"].dropna()
        lo, hi = np.percentile(s, [0.5, 99.5]) if len(s) else (-1, 1)
        lo, hi = min(lo, -0.25), max(hi, 0.1)
        ax.hist(s.clip(lo, hi), bins=40, range=(lo, hi), color=ps.GREY, edgecolor="white", lw=0.3)
        for f in FAMILIES:
            sp = ps.FAMILY[f]
            ax.axvline(fams[(f, H0)], color=sp["color"], ls=sp["ls"], lw=1.2, label=sp["label"])
        ps.style_axes(ax, grid="y", zero="x")
        ax.set_xlabel("stock 30 s S4, lot 1 (ticks)")
        ps.panel(ax, letter, f"{vname}, {len(s)} stocks")
    axes[0].set_ylabel("stocks")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    ps.save(fig, out_dir / "fig_xsec_primary.pdf")
    # drivers
    s = stocks[(stocks["variant"] == "C-filtered") & stocks["retained"]]
    fig, axes = ps.figure(ps.FULL, 2.4, 1, 2, sharey=True)
    for ax, (col, lab, letter) in zip(axes, (("tick_bp", "relative tick size (bp)", "a"), ("dollar_volume_mean", "mean daily dollar volume ($)", "b"))):
        ax.scatter(s[col], s["S4_30_t"], s=6, color=ps.BLUE, alpha=0.6, lw=0)
        for f in FAMILIES:
            sp = ps.FAMILY[f]
            ax.axhline(fams[(f, H0)], color=sp["color"], ls=sp["ls"], lw=1.0, label=sp["label"])
        ax.set_xscale("log")
        ps.style_axes(ax, grid="y", zero="y")
        ax.set_xlabel(lab)
        ps.panel(ax, letter, "C-filtered")
    axes[0].set_ylabel("stock 30 s S4, lot 1 (ticks)")
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    ps.save(fig, out_dir / "fig_xsec_drivers.pdf")
    # persistence
    fig, axes = ps.figure(ps.FULL, 4.4, 2, 2)
    specs = {"C-filtered": dict(color=ps.BLACK, marker="o", ls="-"), "D": dict(color=ps.VERMILLION, marker="s", ls="--")}
    for ax, stat, letter, ttl in ((axes[0, 0], "C", "a", "sign autocorrelation, 5 s bins"), (axes[0, 1], "R", "b", "response R(l), 5 s bins (ticks)")):
        for vname, sp in specs.items():
            a = add[add["variant"] == vname]
            if not len(a):
                continue
            q = np.array([np.nanpercentile(a[f"{stat}{l}_5s"], [25, 50, 75]) for l in LAGS5])
            x = np.array(LAGS5) * 5
            ax.plot(x, q[:, 1], color=sp["color"], marker=sp["marker"], ls=sp["ls"], ms=ps.MS_LINE, label=f"{vname} (median)")
            ps.band(ax, x, q[:, 0], q[:, 2], sp["color"], outline=vname == "D")
        ax.set_xscale("log")
        ax.set_xticks(np.array(LAGS5) * 5, [str(v) for v in np.array(LAGS5) * 5])
        ax.minorticks_off()
        ps.style_axes(ax, grid="y", zero="y")
        ax.set_xlabel("lag (s)")
        ps.panel(ax, letter, ttl)
    axes[0, 0].legend(loc="upper right")
    simf = T["add_families"]
    for ax, stat, letter, ttl in ((axes[1, 0], "C", "c", "sign autocorrelation, 30 s, within windows"), (axes[1, 1], "R", "d", "response, 30 s, within windows (ticks)")):
        a = add[add["variant"] == "C-filtered"]
        x = np.array(LAGS30) * 30
        if len(a):
            q = np.array([np.nanpercentile(a[f"{stat}{l}_30sw"], [25, 50, 75]) for l in LAGS30])
            ax.plot(x, q[:, 1], color=ps.BLACK, marker="o", ms=ps.MS_LINE, label="stocks, C-filtered (median, IQR)")
            ps.band(ax, x, q[:, 0], q[:, 2], ps.BLACK)
        for r in simf.itertuples() if len(simf) else []:
            sp = ps.FAMILY[r.family]
            y = np.array([getattr(r, f"{stat}{l}_30sw") for l in LAGS30])
            lo = np.array([getattr(r, f"{stat}{l}_30sw_lo") for l in LAGS30])
            hi = np.array([getattr(r, f"{stat}{l}_30sw_hi") for l in LAGS30])
            ax.plot(x, y, color=sp["color"], marker=sp["marker"], ls=sp["ls"], ms=ps.MS_LINE, label=sp["label"])
            ps.band(ax, x, lo, hi, sp["color"], outline=True)
        ax.set_xscale("log")
        ax.set_xticks(x, [str(v) for v in x])
        ax.minorticks_off()
        ps.style_axes(ax, grid="y", zero="y")
        ax.set_xlabel("lag (s)")
        ps.panel(ax, letter, ttl)
    axes[1, 0].legend(loc="upper right")
    fig.tight_layout()
    ps.save(fig, out_dir / "fig_xsec_persistence.pdf")


# ====================================================================== report
def fmt(x, d: int = 4) -> str:
    """No result is rounded away: 4 decimals, or 3 significant digits in scientific notation below 0.001."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "NaN"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}"
    x = float(x)
    if x != 0 and abs(x) < 10 ** (-3):
        return f"{x:.3g}"
    return f"{x:.{d}f}"


def pct_s(x) -> str:
    return "NaN" if not np.isfinite(x) else f"{100 * x:.1f}%"


def md_table(df: pd.DataFrame, cols: list, heads: list | None = None, f=None) -> str:
    heads = heads or cols
    lines = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if f and c in f:
                cells.append(f[c](v))
            elif isinstance(v, (float, np.floating)):
                cells.append(fmt(v))
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{int(v):,}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(T: dict, fams: dict, cfg: dict) -> None:
    c = T["completion"]
    stocks, prim = T["stocks"], T["primary"]
    L = ["# TAQ cross-section of order-flow continuation, 2019: results (single pre-registered run)", "",
         f"Plan: simrel/reports/taq_xsec_plan.md (commits 3e10cfb, 4502373). Addendum 1: simrel/reports/taq_xsec_addendum1.md "
         f"(commit {cfg.get('addendum_commit', '0a8874f')}); addendum 2: simrel/reports/taq_xsec_addendum2.md (commit "
         f"{cfg.get('addendum2_commit', 'ef247d3')}). Analysis code: simrel/experiments/taq_xsec_analysis.py. Run started "
         f"{cfg.get('started', '')}, {T['seconds'] / 60:.1f} min. All values below are copied from the CSVs in "
         f"results/simrel/goal2/taq_xsec/, which hold full precision.", "",
         "**This is estimation, not an equivalence test.** The simulated families' values are comparison points (plan section 1).", "",
         "## 1. Completion", ""]
    for k, v in c.items():
        L.append(f"- {k}: {v:,}" if isinstance(v, (int, np.integer)) else f"- {k}: {v}")
    pf = cfg.get("failed_detail")
    L += ["", "**Permanent pull failures:** " + ("none." if not pf else f"{len(pf)}, listed in data/taq_xsec/failed_permanent.csv:"), ""]
    if pf:
        L += [f"- {p} {d}: {why}" for (p, d), why in sorted(pf.items())]
    L += ["", "## 2. Data-rule drops (plan section 6)", "",
          "Stock-days, by first failing reason in the plan's order (no link, pull failed, < 50 trades, invalid NBBO > 5%):", "",
          md_table(T["drops_days"], ["variant", "reason", "stock_days"]), "",
          "Each criterion on its own (a stock-day can meet both):", "", md_table(T["drop_criteria"], ["variant", "criterion", "stock_days_meeting_it"]), "",
          "Stocks dropped:", "", md_table(T["drops_stocks"], ["variant", "reason", "stocks"]), ""]
    for vname in VARIANTS:
        dd = T["drops_days_decile"]
        dd = dd[dd["variant"] == vname].pivot_table(index="reason", columns="decile", values="stock_days", fill_value=0)
        L += [f"Stock-day drops by decile, {vname}:", "", md_table(dd.reset_index(), ["reason"] + list(dd.columns), ["reason"] + [f"d{c}" for c in dd.columns]), ""]
        ds = T["drops_stocks_decile"]
        ds = ds[ds["variant"] == vname].pivot_table(index="reason", columns="decile", values="stocks", fill_value=0)
        if len(ds):
            L += [f"Stock drops by decile, {vname}:", "", md_table(ds.reset_index(), ["reason"] + list(ds.columns), ["reason"] + [f"d{c}" for c in ds.columns]), ""]
    ret = {v: int(((stocks["variant"] == v) & stocks["retained"]).sum()) for v in VARIANTS}
    L += [f"Retained stocks: C-filtered {ret['C-filtered']}, D {ret['D']}. The dropped stocks are listed in dropped_stocks.csv.", "",
          "## 3. Primary result (plan section 7)", "",
          "Share of retained stocks whose 95% day-bootstrap interval for the 30 s S4 (lot 1, ticks) lies entirely at or below "
          "each family's point estimate. Wilson 95% intervals on the shares.", ""]
    for vname in VARIANTS:
        p = prim[prim["variant"] == vname]
        L += [f"**{vname}{' (primary)' if vname == 'C-filtered' else ' (secondary)'}**, overall:", "",
              md_table(p[p["group"] == "all"], ["family", "family_point_ticks", "n_stocks", "k", "share", "wilson_lo", "wilson_hi", "n_interval_nan"],
                       ["family", "family point (ticks)", "stocks", "at or below", "share", "Wilson lo", "Wilson hi", "NaN intervals"]), "",
              f"By decile ({vname}): share [Wilson 95%] (k / n)", ""]
        piv = []
        for d in range(1, 11):
            row = {"decile": d}
            for f in FAMILIES:
                q = p[(p["group"] == f"decile {d}") & (p["family"] == f)].iloc[0]
                row[f] = f"{fmt(q['share'])} [{fmt(q['wilson_lo'])}, {fmt(q['wilson_hi'])}] ({q['k']}/{q['n_stocks']})"
            piv.append(row)
        L += [md_table(pd.DataFrame(piv), ["decile"] + FAMILIES), ""]
    s = stocks[stocks["retained"]]
    L += ["Distribution of the stock-level 30 s S4 in ticks (point estimates):", ""]
    dist = []
    for vname in VARIANTS:
        v = s[s["variant"] == vname]["S4_30_t"].dropna()
        dist.append({"variant": vname, "n": len(v), "p10": np.percentile(v, 10), "p25": np.percentile(v, 25), "median": np.median(v),
                     "p75": np.percentile(v, 75), "p90": np.percentile(v, 90), "mean": v.mean(), "share < 0": (v < 0).mean()})
    L += [md_table(pd.DataFrame(dist), ["variant", "n", "p10", "p25", "median", "p75", "p90", "mean", "share < 0"]), "",
          "Figure: results/simrel/goal2/taq_xsec/fig_xsec_primary.pdf. Per-stock values and intervals: stocks.csv.", "",
          "## 4. Secondary results (plan section 8; none decides anything)", "", "### 4.1 Pooled regressions over valid stock-days", "",
          "OLS; standard errors clustered by stock and by day (Cameron, Gelbach and Miller). Dependent variables in ticks at 30 s.", ""]
    rg = T["regressions"]
    for (vname, dep), g in rg.groupby(["variant", "dependent"], sort=False):
        r0 = g.iloc[0]
        L += [f"**{vname}, {dep}** (N = {int(r0['n_obs']):,} stock-days, {int(r0['n_stocks'])} stocks, {int(r0['n_days'])} days, "
              f"R² = {fmt(r0['r2'])}, excluded non-finite {int(r0['n_excluded_nonfinite'])}, eigenvalues clipped {int(r0['eig_clipped'])}):", "",
              md_table(g, ["regressor", "coef", "se_2way", "t"]), ""]
    L += ["Figure: fig_xsec_drivers.pdf (stock S4 against relative tick size and dollar volume).", "",
          "### 4.2 Horizon profile (mean of stock values; S3 slope and S4 lot 1 in ticks)", ""]
    hp = T["horizon_profile"]
    L += [md_table(hp[hp["group"] == "all"], ["variant", "horizon_s", "n_stocks", "S3_t_mean", "S3_t_median", "S4_t_mean", "S4_t_median",
                                              "family_agent-mix", "family_latent", "family_queue-reactive"]), "",
          "By decile (S4 mean of stock values, ticks):", ""]
    for vname in VARIANTS:
        x = hp[(hp["variant"] == vname) & (hp["group"] != "all")].pivot_table(index="group", columns="horizon_s", values="S4_t_mean", sort=False)
        L += [f"{vname}:", "", md_table(x.reset_index(), ["group"] + list(x.columns), ["decile"] + [f"{h} s" for h in x.columns]), ""]
        x = hp[(hp["variant"] == vname) & (hp["group"] != "all")].pivot_table(index="group", columns="horizon_s", values="S3_t_mean", sort=False)
        L += [f"{vname}, S3 slope mean of stock values (ticks per unit signal):", "", md_table(x.reset_index(), ["group"] + list(x.columns), ["decile"] + [f"{h} s" for h in x.columns]), ""]
    L += ["### 4.3 Time of day (30 s; mean of stock values per half-hour)", ""]
    td = T["time_of_day"]
    for vname in VARIANTS:
        x = td[(td["variant"] == vname) & (td["group"] == "all")]
        L += [f"{vname}, all stocks:", "", md_table(x, ["start", "n_stocks", "S3_t_mean", "S4_t_mean"]), ""]
        piv = td[(td["variant"] == vname) & (td["group"] != "all")].pivot_table(index="group", columns="start", values="S4_t_mean", sort=False)
        L += [f"{vname}, S4 by decile and half-hour (ticks):", "", md_table(piv.reset_index(), ["group"] + list(piv.columns), ["decile"] + list(piv.columns)), ""]
    L += ["### 4.4 Significant continuation (Benjamini-Hochberg at 5%)", "",
          "One-sided bootstrap p-value of S4 < 0 per stock at 30 s, p = (1 + #{draws ≥ 0}) / 2,001.", "",
          md_table(T["bh_counts"], ["variant", "retained", "flagged"]), ""]
    if len(T["bh"]):
        L += [md_table(T["bh"], ["variant", "permno", "ticker", "decile", "tick_bp", "spread_ticks", "S4_30_t", "S4_30_t_lo", "S4_30_t_hi", "p"]), ""]
    else:
        L += ["No stock is flagged in either variant.", ""]
    L += ["## 5. Addendum 1: persistence and response (descriptive)", "",
          "Definitions in simrel/reports/taq_xsec_addendum1.md. C(l): uncentred sign autocorrelation of binned signed volume; "
          "R(l): E[eps_t (m_{t+l} - m_t)] in ticks; lags in bins.", "", "### 5.1 Across stocks, 5 s bins", ""]
    asum = T["add_summary"]
    L += [md_table(asum, ["variant", "statistic", "n_stocks", "p10", "p25", "median", "p75", "p90"]), "", "### 5.2 By decile", ""]
    ad = T["add_decile"]
    L += [md_table(ad, ["variant", "group", "n_stocks", "median_C1_5s", "median_C20_5s", "median_R1_5s", "median_R20_5s", "median_R20_R1_5s",
                        "share_R20_R1_gt1", "share_R20_R1_gt1_lo", "share_R20_R1_gt1_hi", "share_R20_R1_interval_below1", "share_below1_lo", "share_below1_hi"]), "",
          "Rank correlation across stocks with the stock's 30 s S4 in ticks (descriptive, no p-value):", "",
          md_table(T["add_spearman"], ["variant", "x", "y", "spearman", "n_stocks"]), "", "### 5.3 30 s bins: stocks against the simulated families", ""]
    si = T["add_sim_info"]
    if len(T["add_families"]):
        fam = T["add_families"]
        L += [f"Simulated passive episodes: {si.get('episodes')}; complete (all six windows): {si.get('complete_episodes')}; "
              f"incomplete by market: {si.get('incomplete_by_market')}. The local files hold only 30 s data, so the 5 s statistics "
              "cannot be computed for the families (addendum 1, section 6).", "",
              "**Primary (addendum 2): pairs within 600 s windows, all episodes; real side the same.**", "",
              md_table(fam, ["family", "markets_30sw", "episodes_30sw"] + [f"C{l}_30sw" for l in LAGS30] + [f"R{l}_30sw" for l in LAGS30]
                       + ["R10_R1_30sw", "R10_R1_30sw_lo", "R10_R1_30sw_hi"]), "",
              "Family intervals (95%, market-then-episode bootstrap):", "",
              md_table(fam, ["family"] + [f"{st}{l}_30sw_{e}" for st in ("C", "R") for l in LAGS30 for e in ("lo", "hi")]), "",
              "**Sensitivity (addendum 1 as written): one 30 s grid per complete episode; real side all pairs within the day.**", "",
              md_table(fam, ["family", "markets_30s", "episodes_30s"] + [f"C{l}_30s" for l in LAGS30] + [f"R{l}_30s" for l in LAGS30]
                       + ["R10_R1_30s", "R10_R1_30s_lo", "R10_R1_30s_hi"]), "",
              "Share of retained stocks whose value lies below each family's value:", "",
              md_table(T["add_compare"], ["variant", "comparison", "family", "statistic", "family_value", "n_stocks", "share_stocks_below_family"]), ""]
    else:
        L += ["The simulated passive episodes were not found; only the context values below are given.", ""]
    L += ["Context only (not a test; lags in trades, not bins): trade-time R(100)/R(1) medians from "
          "results/simrel/goal2/addendum9/mechanism_validation.csv: queue-reactive 9.2, agent-mix 13.4, held-out latent 17.2; "
          "real INTC, CSCO and MSFT 1.7 to 2.1.", "", "Figure: fig_xsec_persistence.pdf.", "",
          "## 6. Deviations and implementation choices", "",
          "- **Pull retry policy (deviation, operational).** Plan section 9: failures retried twice with backoff. Run 2 left 568 "
          "failed stock-days (532 zero-trade days hit a NULL-handling bug, 35 a reconnect prompt, 1 a network timeout). The code "
          "was fixed (commit d576e34: up to 4 retries with backoff 5, 15, 60, 300 s, reconnection, error classes) and the 568 "
          "stock-days were pulled again; all succeeded. No definition changed. Recorded in addendum 1, section 8, before any "
          "outcome was computed.",
          "- **Prices in 1e-4 dollar units** (round(price × 10,000)), tick = 100 units, as the TAQ check; this keeps mid changes exact.",
          "- **Bins as trades:** each 5 s bin enters segment_summary as a buy of (vs + sv)/2 and a sell of (vs − sv)/2 shares at the "
          "bin's start, so the bin volume is the volume of signed trades and the signed volume is unchanged (plan section 5).",
          "- **Bootstrap draws:** `default_rng([20261129, permno]).integers(0, n, size=(2000, n))` per stock and variant (n = valid "
          "days); the same draws serve every statistic of that stock and variant, including addendum 1.",
          "- **Time of day** at the 30 s horizon; S3 bins assigned by the start time of the return bin, S4 windows w to half-hour "
          "w // 3; pooled by decile as the mean of stock values (the plan names no horizon or pooling for this table).",
          "- **Stock context** (BH list, figures): tick in bp and spread in ticks are means of the stock's valid-day values.",
          "- **Regression inputs:** log dollar volume of the variant's trades; log market cap at 2018-12-31 from CRSP (|prc| × "
          "shrout, thousands of dollars); stock-days with a non-finite dependent variable or regressor are excluded (counts above).",
          "- **Addendum 1, simulated side:** 30 s only, as pre-registered in its section 6. Addendum 2 (committed before this run): "
          "122 of 480 simulated episodes miss a window (agent-mix mostly; two markets entirely), so the primary 30 s comparison uses "
          "pairs within 600 s windows on both sides; addendum 1's cross-window version is reported as a sensitivity.", ""]
    Path(cfg["report"]).write_text("\n".join(L))


# ====================================================================== real run, guard
def real_cfg(procs: int) -> dict:
    sample = pd.read_csv(DATA / "sample.csv")
    unl = pd.read_csv(DATA / "unlinked_days.csv")
    fp = DATA / "failed_permanent.csv"
    failed = {}
    if fp.exists():
        f = pd.read_csv(fp)
        failed = {(int(r.permno), str(r.day)): str(r.reason) for r in f.itertuples()}
    return {"days_dir": DAYS_DIR, "sample": sample[["permno", "decile", "ticker", "mcap", "linked"]],
            "trade_days": pd.read_csv(DATA / "trade_days.csv")["day"].astype(str).tolist(),
            "unlinked": set(zip(unl["permno"].astype(int), unl["day"].astype(str))), "failed": failed, "failed_detail": failed,
            "out_dir": OUT, "report": REPORT, "figures": True, "procs": procs, "families": family_points(), "sim": True,
            "stockday_out": DATA / "analysis_stockdays.parquet"}


def guard() -> str | None:
    if not (DATA / "PULL_COMPLETE").exists():
        return "data/taq_xsec/PULL_COMPLETE does not exist"
    for m in ("ANALYSIS_STARTED", "ANALYSIS_DONE"):
        if (DATA / m).exists():
            return f"data/taq_xsec/{m} exists (the analysis runs once)"
    return None


def dryrun() -> int:
    """Guard and job list only: checks that every linked stock-day is a file, an unlinked day or a permanent failure.
    Reads file names, not stock-day contents."""
    g = guard()
    print(f"guard: {'would refuse: ' + g if g else 'would run'}")
    cfg = real_cfg(1)
    cfg["dry_run"] = True
    r = analyze(cfg)
    for k, v in r["completion"].items():
        print(f"  {k}: {v}")
    print(f"  families (30 s S4 lot 1, ticks): { {f: cfg['families'][(f, H0)] for f in FAMILIES} }")
    return 0


def run(procs: int) -> int:
    if not (DATA / "PULL_COMPLETE").exists():
        print("refusing: data/taq_xsec/PULL_COMPLETE does not exist", file=sys.stderr)
        return 2
    for m in ("ANALYSIS_STARTED", "ANALYSIS_DONE"):
        if (DATA / m).exists():
            print(f"refusing: data/taq_xsec/{m} exists (the analysis runs once)", file=sys.stderr)
            return 2
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    (DATA / "ANALYSIS_STARTED").write_text(started + "\n")
    cfg = real_cfg(procs)
    cfg["started"] = started
    for key, fn in (("addendum_commit", "taq_xsec_addendum1.md"), ("addendum2_commit", "taq_xsec_addendum2.md")):
        cfg[key] = subprocess.run(["git", "log", "-1", "--format=%h", "--", f"simrel/reports/{fn}"], cwd=ROOT, capture_output=True,
                                  text=True).stdout.strip()
    analyze(cfg)
    (DATA / "ANALYSIS_DONE").write_text(f"{started}\n{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else max(1, (os.cpu_count() or 2) - 1)
    if cmd == "run":
        sys.exit(run(procs))
    elif cmd == "dryrun":
        sys.exit(dryrun())
    elif cmd == "synthetic":
        from simrel.experiments import taq_xsec_validate as V
        sys.exit(V.synthetic(procs))
    elif cmd == "reproduce":
        from simrel.experiments import taq_xsec_validate as V
        sys.exit(V.reproduce(procs))
