"""
Small-tick robustness pilot: markets, regimes and jobs (plan: simrel/reports/small_tick_pilot_plan.md, commit 299514a).

Markets XST_aNN / XST_lNN from default_rng(20261218): a fixed block of 30 agent-mix draws, then 30 latent draws. Each
market is run in five regimes (reference 10 bp, T-large, T-medium, T-small, L) and two gap variants. Mechanisms are
held in bp through k = p0 / 1000 (reference_worlds/agent_mix.py, latent.py); the predator is unchanged (ticks).
No Test A or Test B market, fitted candidate or trust rule is used here.

Seeds: viability twins 2000-2039; calibration 20000-20191; gate check 40000-40047; timing 90000-90009; evaluation 0-99.
"""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

from simrel.configs import reference as C  # noqa: E402
from simrel.core import Task  # noqa: E402
from simrel.eventsim import GRID_DT, run_twin_set  # noqa: E402
from simrel.lob import Book  # noqa: E402
from simrel.metrics.cost import episode_metrics  # noqa: E402
from simrel.metrics.realism import episode_stats  # noqa: E402
from simrel.policies.reactive import reactive_candidate_set  # noqa: E402
from simrel.reference_worlds import latent, sampled  # noqa: E402
from simrel.reference_worlds import reactive as RX  # noqa: E402
from simrel.reference_worlds.agent_mix import AgentMix  # noqa: E402

OUT = ROOT / "results" / "simrel" / "small_tick_pilot"
RAW = OUT / "raw"
DRAW_SEED = 20261218
N_PER_FAMILY = 30
SEED_VIAB, SEED_CAL, SEED_CHECK, SEED_TIMING = 2000, 20000, 40000, 90000
N_VIAB, N_CAL, N_CHECK = 40, 192, 48
WARMUP_S, EPISODE_S = 600.0, 3600.0  # passive episodes: warm-up, then a one-hour sample on the 5 s grid
WILD_BP = 300.0
VOL_HORIZON_S, VOL_STEP_S = 600.0, 60.0
PRED_WARMUP_S = 1200.0  # run_twin_set's warm-up (the predator's trigger times are measured from it)

# regime -> p0 (ticks of the initial price); tick in bp = 1e4 / p0
P0 = {"ref": 1000, "T_large": 2309, "T_medium": 10101, "T_small": 33333, "L": 5261}
PRIMARY = ["ref", "T_large", "T_medium", "T_small", "L"]
GATED = ["L", "T_large", "T_medium", "T_small"]  # calibration order (plan section 8)
VARIANTS = {"T_small_nogap": "T_small", "L_gaps": "L"}  # gap variant -> its primary regime
L_TARGETS = {"spread_ticks": 1.00, "tob_over_v10": 0.0121}
L_GRID = [{"inside_prob": a, "level_p_ticks": b, "limit_size_mult": c}
          for a in (0.4, 0.6, 0.8) for b in (0.35, 0.5, 0.7) for c in (1, 2, 3)]  # plan (step 2)
# addendum 1: limit sizes x {0.25, 0.5, 1, 2, 3} and noise market orders x {1, 1.5, 2}
L_GRID_A1 = [{"inside_prob": a, "level_p_ticks": b, "limit_size_mult": c, "market_mult": d}
             for a in (0.4, 0.6, 0.8) for b in (0.35, 0.5, 0.7) for c in (0.25, 0.5, 1, 2, 3) for d in (1.0, 1.5, 2.0)]
MAX_EMPTY_SIDE = 0.05  # addendum 1: each side of the book empty at most 5% of the 5 s grid samples (L)


def tick_bp(regime: str) -> float:
    return 1e4 / P0[VARIANTS.get(regime, regime)]


# ---- markets
def draws() -> dict:
    """name -> (family, values): 30 agent-mix draws, then 30 latent draws, from default_rng(20261218)."""
    rng = np.random.default_rng(DRAW_SEED)
    out = {}
    for k in range(1, N_PER_FAMILY + 1):
        out[f"XST_a{k:02d}"] = ("am", sampled.draw(rng, sampled.AM_RANGES))
    for k in range(1, N_PER_FAMILY + 1):
        out[f"XST_l{k:02d}"] = ("latent", latent.draw(rng))
    return out


DRAWS = draws()


def regime_kw(regime: str, family: str, l_setting: dict | None = None) -> dict:
    """World keyword changes of a regime. L uses the family's frozen placement setting (l_setting)."""
    if regime == "ref":
        return {}
    base = VARIANTS.get(regime, regime)
    kw = {"tick_bp": 1e4 / P0[base]}
    if base == "L":
        s = dict(l_setting or {})
        if family != "am":
            s.pop("inside_prob", None)  # the latent family has no inside-spread placement
        kw.update(s)
        kw["contiguous"] = regime == "L"  # L: no gaps (primary); L_gaps: native placement
    elif regime == "T_small_nogap":
        kw["contiguous"] = True
    return kw


def base_world(market: str, kw: dict, seed: int, fund_vol: float | None = None):
    fam, vals = DRAWS[market]
    vals = dict(vals) if fund_vol is None else {**vals, "fund_vol": float(fund_vol)}
    if fam == "am":
        return AgentMix(replace(sampled.params("am", vals), **kw), seed)
    return latent.LatentLiquidity(replace(latent.LatentParams(**vals), **kw), seed)


def factory(market: str, kw: dict, fund_vol: float | None = None):
    return lambda seed: base_world(market, kw, seed, fund_vol)


# ---- passive episodes (calibration statistics only)
def passive_job(args) -> dict:
    """One passive episode: mid (ticks) on the 5 s grid, spread, top of book, volume, and 60 s book descriptives."""
    market, kw, fund_vol, seed = args
    warnings.filterwarnings("ignore")
    t_wall = time.time()
    model = base_world(market, kw, seed, fund_vol)
    book, tape, t = Book(), [], 0.0
    model.init_book(book)
    mids, spr, tob, dpb, gaps, pairs = [], [], [], [], 0, 0
    n_bid_empty = n_ask_empty = 0
    last, n_warm, k = float(model.p0), 0, 0
    span = int(round(10 * model.p0 / 1000))  # 100 bp in ticks
    while t < WARMUP_S + EPISODE_S - 1e-9:
        if abs(t - WARMUP_S) < 1e-9:
            n_warm = len(tape)
        if t >= WARMUP_S - 1e-9:
            bb, ba = book.best_bid(), book.best_ask()
            last = model.mid(book, last)
            mids.append(last)
            n_bid_empty += bb is None
            n_ask_empty += ba is None
            if bb is not None and ba is not None:
                spr.append(ba - bb)
                tob.append(book.level_qty("bid", bb) + book.level_qty("ask", ba))
            if k % 12 == 0:
                dpb.append(0.5 * (book.depth_within("bid", span) + book.depth_within("ask", span)) / 100.0)
                for side in ("bid", "ask"):
                    ps = book.prices(side, 10)
                    d = np.abs(np.diff(ps))
                    gaps += int((d > 1).sum())
                    pairs += len(d)
            k += 1
        model.advance(book, t, t + GRID_DT, tape)
        t += GRID_DT
    mids.append(model.mid(book, last))
    mid = np.asarray(mids)
    vol = float(sum(abs(x[1]) for x in tape[n_warm:]))
    return {"market": market, "seed": seed, "p0": model.p0, "mid": mid.astype(np.float64),
            "spread_ticks": float(np.mean(spr)) if spr else np.nan,
            "spread_bps": float(np.mean(np.asarray(spr) / mid[: len(spr)] * 1e4)) if spr else np.nan,
            "one_sided_share": 1.0 - len(spr) / (len(mids) - 1),
            "bid_empty_share": n_bid_empty / (len(mids) - 1), "ask_empty_share": n_ask_empty / (len(mids) - 1), "tob": float(np.mean(tob)) if tob else np.nan,
            "v10": vol / (EPISODE_S / 600.0), "depth_per_bp": float(np.mean(dpb)), "gap_rate": gaps / pairs if pairs else np.nan,
            "n_levels_end": len(book.bids) + len(book.asks), "wall_s": time.time() - t_wall}


def window_moves_bp(row: dict) -> np.ndarray:
    m = np.asarray(row["mid"], float)
    k, s = int(round(VOL_HORIZON_S / GRID_DT)), int(round(VOL_STEP_S / GRID_DT))
    return ((m[k:] - m[:-k]) / row["p0"] * 1e4)[::s]


def _ss(rows: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per episode: sum of squared non-wild 600 s moves (bp^2), their count, and the count of wild windows."""
    ss, n, w = [], [], []
    for r in rows:
        d = window_moves_bp(r)
        ok = np.abs(d) <= WILD_BP
        ss.append(float((d[ok] ** 2).sum()))
        n.append(int(ok.sum()))
        w.append(int((~ok).sum()))
    return np.array(ss), np.array(n, float), np.array(w, float)


def return_var_bp(rows: list) -> float:
    ss, n, _ = _ss(rows)
    return float(ss.sum() / n.sum())


def wild_share(rows: list) -> float:
    _, n, w = _ss(rows)
    return float(w.sum() / (n.sum() + w.sum()))


def ratio_ci(on: list, off: list, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Variance ratio on / off and its bootstrap 95% interval (episodes resampled, same seeds in both), as
    lambda_pilot_calib.ratio_ci."""
    (a, na, _), (b, nb, _) = _ss(on), _ss(off)
    idx = np.random.default_rng(seed).integers(0, len(a), size=(n_boot, len(a)))
    boot = (a[idx].sum(1) / na[idx].sum(1)) / (b[idx].sum(1) / nb[idx].sum(1))
    return float((a.sum() / na.sum()) / (b.sum() / nb.sum())), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def summarise(rows: list) -> dict:
    return {"spread_ticks": float(np.nanmean([r["spread_ticks"] for r in rows])),
            "spread_bps": float(np.nanmean([r["spread_bps"] for r in rows])),
            "tob_over_v10": float(np.nanmean([r["tob"] for r in rows]) / np.mean([r["v10"] for r in rows])),
            "tob": float(np.nanmean([r["tob"] for r in rows])), "v10": float(np.mean([r["v10"] for r in rows])),
            "depth_per_bp": float(np.mean([r["depth_per_bp"] for r in rows])),
            "gap_rate": float(np.nanmean([r["gap_rate"] for r in rows])),
            "one_sided_share": float(np.mean([r["one_sided_share"] for r in rows])),
            "bid_empty_share": float(np.mean([r.get("bid_empty_share", np.nan) for r in rows])),
            "ask_empty_share": float(np.mean([r.get("ask_empty_share", np.nan) for r in rows])),
            "var_bp2": return_var_bp(rows), "wild_share": wild_share(rows),
            "episode_wall_s": float(np.mean([r["wall_s"] for r in rows]))}


# ---- twins and evaluation jobs
def _task(q: int) -> Task:
    t = C.TASK
    return Task(t.side, q, t.horizon_s, t.n_slices, t.post_s)


def twin_job(args) -> dict:
    """Unperturbed twin of the standard task (viability; its in-window volume is the regime's reference volume)."""
    market, regime, kw, fund_vol, seed = args
    warnings.filterwarnings("ignore")
    row = {"market": market, "regime": regime, "seed": seed, "failed": None}
    try:
        row.update(episode_stats(run_twin_set(factory(market, kw, fund_vol), market, seed, _task(0), {})["none"]))
    except Exception as err:
        row["failed"] = repr(err)[:200]
    return row


def viability(rows: list) -> dict:
    ok = [r for r in rows if not r.get("failed")]
    fail = 1.0 - len(ok) / len(rows)
    wild = float(np.mean([r["move_bps_abs"] > C.WILD_MOVE_BPS for r in ok])) if ok else 1.0
    return {"fail_share": fail, "wild_twin_share": wild, "viable": bool(fail <= C.MAX_FAIL_SHARE and wild <= C.MAX_WILD_SHARE),
            "volume": float(np.mean([r["volume"] for r in ok])) if ok else float("nan"),
            "twin_spread_bps": float(np.mean([r["spread_bps"] for r in ok])) if ok else float("nan")}


def _mark(rec) -> float:
    """Price at which a predator's remaining inventory is valued: the twin's last mid (as reactive_pilot._mark)."""
    from simrel.experiments import reactive_pilot as RP
    return RP._mark(rec)


def truth_job(args) -> list:
    """One evaluation job: twin and every strategy (reactive set), both sizes, under one predator arm ("off" = Run A)."""
    market, regime, kw, fund_vol, volume, arm, seed = args[:7]
    sizes = args[7] if len(args) > 7 else C.SIZES
    warnings.filterwarnings("ignore")
    pp = RX.round2_params(arm, volume)
    tick = 1e4 / base_world(market, kw, 0, fund_vol).p0
    rows, t_start = [], time.time()
    for f in sizes:
        q = max(int(f * volume) // 100 * 100, 100)
        pol = reactive_candidate_set(f, market, seed)
        try:
            rec, led = RX.Recorder(), RX.Recorder()
            fac = lambda s: RX.ReactiveWorld(base_world(market, kw, s, fund_vol), RX.Predator(pp, s, rec), led)  # noqa: E731
            recs = run_twin_set(fac, market, seed, _task(q), pol)
        except Exception as err:
            rows.append({"market": market, "regime": regime, "arm": arm, "seed": seed, "size_frac": f, "failed": repr(err)[:200]})
            continue
        preds, ledgers = rec.by_run(pol), led.by_run(pol)
        twin = recs["none"]
        for name, r in recs.items():
            row = episode_metrics(r, twin) if name != "none" else {"policy": "none", "seed": seed, "failed": twin.failed}
            row.update({"market": market, "regime": regime, "arm": arm, "size_frac": f, "qty": q, "arrival_mid": twin.arrival_mid,
                        "tick_bp": tick, "volume_ref": volume})
            pr = preds[name]
            row.update(pr.summary(PRED_WARMUP_S, _mark(r)))
            led_n = ledgers[name]
            row.update({"fill_by_trader": led_n["trader"], "fill_by_background": led_n["background"],
                        "bg_cancel": led_n["bg_cancel"], "own_cancel": led_n["own_cancel"]})
            in_task = [x for x in pr.triggers if PRED_WARMUP_S <= x[0] <= PRED_WARMUP_S + C.TASK.horizon_s and x[1] == -1]
            row["trig_task"] = bool(in_task)
            row["trig_task_first_s"] = in_task[0][0] - PRED_WARMUP_S if in_task else np.nan
            rows.append(row)
    for r in rows:
        r["job_wall_s"] = time.time() - t_start
    return rows


def load_json(path: Path):
    return json.loads(Path(path).read_text())
