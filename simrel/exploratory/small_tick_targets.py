"""Small-tick pilot, step 1: calibration targets for the liquid regime L from data already on disk (no WRDS, no simulator).

Per stock (INTC, CSCO, MSFT) and day (the eight sample days), 09:45-15:45:
  TAQ NBBO (data/taq/*_nbbo.parquet; same filters as simrel/experiments/taq_check.load_taq: no suffix, positive,
  not locked or crossed):
    tick_bp            1 cent / time-weighted mean mid x 1e4
    spread_ticks       time-weighted mean NBBO spread / 1 cent
    tob_over_v10       time-weighted mean (best bid size + best ask size) / mean ten-minute volume
    jumps              nonzero changes of the NBBO mid between consecutive valid records, in ticks (shares by size)
  TAQ trades (data/taq/*_trades.parquet; no suffix, correction 00): ten-minute volume = shares 09:45-15:45 / 36.
  ITCH books (~/simdata/itch/*.npz, Nasdaq ten-level book after every message), sampled every second:
    gap_rate           share of adjacent occupied price levels (top ten, each side) more than one tick apart
    gap_top5_share     share of seconds with at least one gap among the best five levels of a side
    itch_spread_ticks  mean Nasdaq spread in ticks
Stock values are medians over days; the regime target is the median over the three stocks.

    python simrel/exploratory/small_tick_targets.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from simrel.data import lobster as L  # noqa: E402

TAQ = ROOT / "data" / "taq"
ITCH = Path("~/simdata/itch").expanduser()
OUT = ROOT / "results" / "simrel" / "small_tick_pilot" / "targets"
SYMS = ["INTC", "CSCO", "MSFT"]
DAYS = ["2019-01-30", "2019-03-27", "2019-07-30", "2019-08-30", "2019-10-18", "2019-10-30", "2019-12-30", "2020-01-30"]
NS = 10**9
T0, T1 = (9 * 3600 + 45 * 60) * NS, (15 * 3600 + 45 * 60) * NS
JUMP_BINS = [0.5, 1.0, 1.5, 2.0]  # shares at exactly these sizes, and above 2


def taq_day(sym: str, day: str) -> dict:
    nb = pd.read_parquet(TAQ / f"{sym}_{day}_nbbo.parquet")
    nb = nb[nb["sym_suffix"].isna()]
    t = nb["t_ns"].to_numpy(np.int64)
    bid, ask = nb["best_bid"].fillna(0).to_numpy(float), nb["best_ask"].fillna(0).to_numpy(float)
    bs, as_ = nb["best_bidsizeshares"].fillna(0).to_numpy(float), nb["best_asksizeshares"].fillna(0).to_numpy(float)
    ok = (bid > 0) & (ask > 0) & (np.round(ask * 1e4) > np.round(bid * 1e4))
    t, bid, ask, bs, as_ = t[ok], bid[ok], ask[ok], bs[ok], as_[ok]
    # time weights inside [T0, T1): the record in force from its time to the next record
    i0 = max(np.searchsorted(t, T0, side="right") - 1, 0)
    i1 = np.searchsorted(t, T1, side="left")
    tt = np.clip(t[i0:i1], T0, T1)
    dur = np.diff(np.r_[tt, T1]).astype(float)
    sl = slice(i0, i1)
    mid = 0.5 * (bid[sl] + ask[sl])
    w = dur / dur.sum()
    mean_mid = float((mid * w).sum())
    spread_t = float((((ask[sl] - bid[sl]) / 0.01) * w).sum())
    tob = float(((bs[sl] + as_[sl]) * w).sum())
    seg = (t >= T0) & (t < T1)
    m = 0.5 * (bid[seg] + ask[seg])
    d = np.round(np.abs(np.diff(m)) / 0.01 * 2) / 2  # in ticks, to the half tick
    d = d[d > 0]
    tr = pd.read_parquet(TAQ / f"{sym}_{day}_trades.parquet", columns=["t_ns", "sym_suffix", "tr_corr", "size"])
    tr = tr[tr["sym_suffix"].isna() & (tr["tr_corr"] == "00") & (tr["t_ns"] >= T0) & (tr["t_ns"] < T1)]
    v10 = float(tr["size"].sum()) / 36.0
    r = {"symbol": sym, "day": day, "tick_bp": 0.01 / mean_mid * 1e4, "spread_ticks": spread_t, "spread_bp": spread_t * 0.01 / mean_mid * 1e4,
         "tob_shares": tob, "v10_shares": v10, "tob_over_v10": tob / v10, "n_mid_changes": int(len(d))}
    for b in JUMP_BINS:
        r[f"jump_{b:g}"] = float((d == b).mean())
    r["jump_gt2"] = float((d > 2).mean())
    return r


def itch_day(sym: str, day: str) -> dict:
    msg, book = L.load_day(ITCH, sym, day)
    t = msg[:, 0]
    g = np.arange(T0, T1, NS)
    idx = np.searchsorted(t, g, side="right") - 1
    b = book[idx[idx >= 0]]
    pairs = gaps = 0
    top5 = []
    for side, pcol in (("ask", 0), ("bid", 2)):
        px = b[:, [4 * lvl + pcol for lvl in range(10)]].astype(float)
        sz = b[:, [4 * lvl + pcol + 1 for lvl in range(10)]].astype(float)
        occ = (np.abs(px) < L.EMPTY) & (sz > 0)
        dp = np.abs(np.diff(px, axis=1)) / L.TICK
        both = occ[:, 1:] & occ[:, :-1]
        pairs += int(both.sum())
        gaps += int((both & (dp > 1.0 + 1e-9)).sum())
        top5.append(((both[:, :4]) & (dp[:, :4] > 1.0 + 1e-9)).any(axis=1))
    ok = (b[:, 0] < L.EMPTY) & (b[:, 2] > -L.EMPTY)
    return {"symbol": sym, "day": day, "gap_rate": gaps / pairs, "gap_top5_share": float(np.mean(np.r_[top5[0], top5[1]])),
            "itch_spread_ticks": float(np.mean((b[ok, 0] - b[ok, 2]) / L.TICK))}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    taq = pd.DataFrame([taq_day(s, d) for s in SYMS for d in DAYS])
    itch = pd.DataFrame([itch_day(s, d) for s in SYMS for d in DAYS])
    days = taq.merge(itch, on=["symbol", "day"])
    days.to_csv(OUT / "liquid_targets_days.csv", index=False)
    stock = days.drop(columns="day").groupby("symbol").median()
    stock.loc["L target (median of the three)"] = stock.median()
    stock.to_csv(OUT / "liquid_targets.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(stock.round(4).T.to_string())


if __name__ == "__main__":
    main()
