"""
All figures of the manuscript, from the committed result files only (numbers from the Goal 1 report tables are listed
inline with their source).

    python paper_unreliable_advice/make_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "results" / "simrel" / "goal2"
FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)
for old in FIG.glob("*.pdf"):
    old.unlink()
# Okabe-Ito colourblind-safe palette, fixed assignment by meaning throughout
C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "vermillion": "#D55E00", "purple": "#CC79A7",
     "sky": "#56B4E9", "yellow": "#F0E442", "grey": "#666666", "black": "#000000", "light": "#DDDDDD"}
TWAP_C, TRUE_C, FIT_C, ENS_C = C["black"], C["green"], C["vermillion"], C["orange"]
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2, "pdf.fonttype": 42,
                     "font.family": "sans-serif", "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
COL, WIDE = 3.45, 7.1  # IEEE single column and full width, inches
rng = np.random.default_rng(20261207)


def boot_ci(v, B=2000):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


def dot(ax, y, e, lo, hi, colr, ms=3.2):
    ax.plot([lo, hi], [y, y], color=colr, lw=1.4, solid_capstyle="round")
    ax.plot([e], [y], "o", ms=ms, color=colr, mec="white", mew=0.5)


# --------------------------------------------------------------------------------------------- 1 design
def f01_design():
    fig, ax = plt.subplots(figsize=(WIDE, 2.7))
    ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")

    def box(x, y, w, h, title, body, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=C["grey"], lw=0.6))
        ax.text(x + w / 2, y + h - 1.2, title, ha="center", va="top", fontsize=6.6, weight="bold")
        ax.text(x + w / 2, y + h - 4.4, body, ha="center", va="top", fontsize=5.8, linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.8, color=C["grey"]))

    box(1, 18, 22.5, 20.5, "Agreement (Sec. IV)", "Nasdaq ITCH, 3 stocks\n5 simulator versions\nconfirmed on CSCO, MSFT\n\nDo realistic simulators\nagree on the decision?", "#EAF3FA")
    box(26, 18, 22.5, 20.5, "Reliability (Sec. V)", "26 reference markets\nwith known true costs\n29 fitted candidates\n+ held-out family (6)\n\nWhat predicts\ngood advice?", "#EAF6F1")
    box(51, 18, 22.5, 20.5, "Validation (Sec. VI)", "develop on 42 markets\nread once on Test A (16)\nconfirm on Test B (48)\n\nTrust rules, mechanism\ncorrection, TRADES", "#FBF1E3")
    box(76, 18, 22.5, 20.5, "Own executions (VII)", "past executions alone\nand with a simulator\nprior\n\nHow much real trading\nreplaces a simulator?", "#F7EAF2")
    for x in (23.9, 48.9, 73.9):
        arrow(x, 28, x + 1.8, 28)
    ax.add_patch(FancyBboxPatch((12, 1.2), 76, 12.6, boxstyle="round,pad=0.4,rounding_size=1.2", fc="white", ec=C["black"], lw=0.8))
    ax.text(50, 13.2, "Evidence triangle (Sec. VIII)", ha="center", va="top", fontsize=6.6, weight="bold")
    ax.text(50, 9.6, "passive market data → cannot identify the response to one's own orders\n"
            "fitted simulators → confidently wrong when misspecified\n"
            "own executions → weak at realistic budgets", ha="center", va="top", fontsize=5.8, linespacing=1.4)
    for x in (12.2, 37.2, 62.2, 87.2):
        arrow(x, 17.4, min(max(x, 24), 76), 14.6)
    save(fig, "f01_design.pdf")


# --------------------------------------------------------------------------------------------- 2-3 real data
GOAL1 = ["Hawkes original", "Hawkes queue", "Hawkes refill", "ABIDES original", "ABIDES calibrated"]
GC = {"Hawkes original": C["blue"], "Hawkes queue": C["sky"], "Hawkes refill": C["green"], "ABIDES original": C["vermillion"], "ABIDES calibrated": C["orange"]}


def f02_goal1():
    # decision statistic D at 10% size with 95% intervals (seeds resampled within slices); study report, Goal 1
    D = {"INTC": [(3.53, 1.94, 5.31), (21.50, 16.32, 26.72), (0.35, -0.60, 1.40), (-4.10, -4.50, -3.68), (-0.74, -0.95, -0.54)],
         "CSCO": [(2.20, 0.88, 3.58), (8.82, 4.87, 13.16), (0.93, 0.34, 1.54), (-4.95, -5.50, -4.39), (-0.74, -1.00, -0.46)],
         "MSFT": [(2.23, 0.72, 3.81), (0.03, -1.96, 2.02), (-0.49, -1.25, 0.25), (-2.36, -3.88, -0.69), (0.09, -2.38, 2.57)]}
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    for si, s in enumerate(D):
        for k, (e, lo, hi) in enumerate(D[s]):
            y = si * 6.2 + k
            dot(ax, y, min(e, 12), max(lo, -7), min(hi, 12.6), GC[GOAL1[k]])
            if e > 12:
                ax.annotate(f"{e:.1f} →", (12, y), xytext=(-22, -2), textcoords="offset points", fontsize=5.5, color=C["grey"], ha="right")
    ax.axvline(0, color=C["black"], lw=0.6)
    ax.set_yticks([si * 6.2 + 2 for si in range(3)])
    ax.set_yticklabels([f"{s}\n({'discovery' if s == 'INTC' else 'confirmatory'})" for s in D])
    ax.invert_yaxis(); ax.set_xlim(-7, 13); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("D = cost(TWAP) − cost(sell at once), bp   (>0: advises selling at once)")
    ax.legend(handles=[plt.Line2D([], [], color=GC[n], marker="o", ms=3, lw=1.2, label=n) for n in GOAL1],
              loc="upper center", bbox_to_anchor=(0.5, 1.3), ncol=3, frameon=False, handlelength=1.2, columnspacing=0.8)
    save(fig, "f02_goal1.pdf")


def f03_goal1_mechanism():
    stocks = ["INTC", "CSCO", "MSFT"]
    # cost of selling at once at 10% (bp) and the real band (hidden-liquidity lower bound to visible-book upper bound)
    band = {"INTC": (3.50, 4.16), "CSCO": (2.46, 2.88), "MSFT": (3.60, 4.01)}
    imm = {"Hawkes original": (2.91, 2.37, 3.67), "Hawkes queue": (6.83, 4.31, 5.70), "Hawkes refill": (1.72, 1.58, 1.82),
           "ABIDES original": (7.55, 8.90, 5.05), "ABIDES calibrated": (2.02, 2.12, 3.60)}
    # TWAP peak impact at 10% (bp): literature square-root band and impact measured with synthetic metaorders
    lit, meas = (0.9, 4.4), {"INTC": 5.8, "CSCO": 5.6, "MSFT": 6.5}
    imp = {"Hawkes original": (8.2, 7.4, 12.1), "Hawkes queue": (56.8, 32.2, 23.6), "Hawkes refill": (2.3, 2.0, 3.6),
           "ABIDES original": (1.6, 1.4, 3.0), "ABIDES calibrated": (0.4, 0.5, 4.7)}
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 1.9))
    w = 0.15
    for ax, data, title, ylab, cap in ((axes[0], imm, "(a) cost of selling at once", "bp", 10.5), (axes[1], imp, "(b) TWAP peak impact", "bp", 15)):
        for i, s in enumerate(stocks):
            if data is imm:
                ax.add_patch(Rectangle((i - 0.42, band[s][0]), 0.84, band[s][1] - band[s][0], color=C["light"], lw=0, zorder=0))
            else:
                ax.add_patch(Rectangle((i - 0.42, lit[0]), 0.84, lit[1] - lit[0], color=C["light"], lw=0, zorder=0))
                ax.plot([i - 0.42, i + 0.42], [meas[s]] * 2, color=C["black"], lw=0.9, ls="--", zorder=1)
            for k, n in enumerate(GOAL1):
                v = data[n][i]
                ax.bar(i + (k - 2) * w, min(v, cap), w * 0.92, color=GC[n], zorder=2)
                if v > cap:
                    ax.text(i + (k - 2) * w, cap + 0.2, f"{v:.0f}", ha="center", va="bottom", fontsize=5.5, color=C["grey"])
        ax.set_xticks(range(3)); ax.set_xticklabels(stocks); ax.set_ylabel(ylab); ax.set_title(title, loc="left")
        ax.set_ylim(0, cap + 1.6)
    axes[0].text(2.45, 3.8, "real band", fontsize=5.8, color=C["grey"], va="center")
    axes[1].text(2.45, 2.6, "literature\nband", fontsize=5.8, color=C["grey"], va="center")
    axes[1].text(2.45, 6.6, "measured", fontsize=5.8, color=C["black"], va="center")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GC[n], label=n) for n in GOAL1], loc="lower center", ncol=5,
               frameon=False, bbox_to_anchor=(0.5, -0.04), handlelength=1.0)
    fig.tight_layout(rect=(0, 0.08, 0.97, 1), w_pad=2.5)
    save(fig, "f03_goal1_mechanism.pdf")


# --------------------------------------------------------------------------------------------- 4-5 measures and curse
def f04_measures():
    t = pd.read_csv(RES / "lob_impact" / "B1_correlations.csv")
    names = {"order_book": "LOB-Bench order book", "price": "LOB-Bench price", "impact": "LOB-Bench impact score",
             "trade_response_error": "trade response", "li_flow_error": "LOB-Impact flow (free run)",
             "li_response_error": "LOB-Impact response (free run)", "li_law_error": "LOB-Impact impact law",
             "li_peak_error": "LOB-Impact peak impact", "metaorder_impact_error": "own TWAP impact (metaorder)"}
    order = list(names)
    fig, ax = plt.subplots(figsize=(COL, 2.2))
    for j, (sub, colr, lab) in enumerate((("all", C["blue"], "all 26 markets"), ("agent-mix markets only", C["vermillion"], "agent-mix only"))):
        g = t[t.subset == sub].set_index("measure")
        for k, m in enumerate(order):
            r = g.loc[m]
            dot(ax, k + (j - 0.5) * 0.32, r.spearman, r.lo, r.hi, colr, ms=2.8)
        ax.plot([], [], "o-", color=colr, ms=2.8, label=lab)
    ax.axvline(0, color=C["black"], lw=0.6)
    ax.axhspan(6.5, 8.6, color=C["light"], alpha=0.6, lw=0, zorder=0)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([names[m] for m in order]); ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("rank correlation with good advice (positive: better score, lower regret)")
    ax.text(0.01, 7.55, "interventional", transform=ax.get_yaxis_transform(), ha="left", fontsize=5.8, color=C["grey"])
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2, handlelength=1.2)
    save(fig, "f04_measures.pdf")


def f05_curse():
    t = pd.read_csv(RES / "diagnostic" / "per_strategy.csv")
    short = {"P1_immediate": "sell at once", "P2_front_b2": "front b2", "P2_front_b4": "front b4", "P3_back_b-2": "back b−2",
             "P4_pov_1x": "POV 1×", "P4_pov_2x": "POV 2×", "P5_liquidity": "liquidity", "P6_signal_momentum": "momentum",
             "P6_signal_reversal": "reversal", "P7_risk_0.5": "risk 0.5", "P7_risk_2": "risk 2"}
    fig, ax = plt.subplots(figsize=(COL, 2.2))
    lim = (-10, 4)
    ax.plot(lim, lim, color=C["grey"], lw=0.7, ls="--")
    ax.axhline(0, color=C["light"], lw=0.6); ax.axvline(0, color=C["light"], lw=0.6)
    for _, r in t.iterrows():
        ax.scatter(r.mean_true_gain, r.mean_pred_gain, s=8 + 0.6 * r.picked, color=C["vermillion"] if r.picked > 60 else C["blue"],
                   alpha=0.85, edgecolor="white", lw=0.5, zorder=3)
        off = {"P6_signal_momentum": (-36, 6), "P2_front_b2": (2, 8), "P5_liquidity": (9, -1)}.get(r.strategy, (3, 2))
        ax.annotate(short.get(r.strategy, r.strategy), (r.mean_true_gain, r.mean_pred_gain), xytext=off, textcoords="offset points", fontsize=5.5)
    ax.set_xlim(*lim); ax.set_ylim(-3.5, 2.5)
    ax.set_xlabel("true gain over TWAP (bp)"); ax.set_ylabel("predicted gain over TWAP (bp)")
    ax.text(-9.7, 2.1, "marker area: times recommended", fontsize=5.8, color=C["grey"])
    ax.text(2.2, 1.0, "accurate", fontsize=5.8, color=C["grey"], rotation=40)
    save(fig, "f05_curse.pdf")


# --------------------------------------------------------------------------------------------- 6-8 reliability
def f06_budget():
    b = pd.read_csv(RES / "addendum9" / "regret_by_budget_summary.csv")
    fams = [("agent-mix", "agent-mix (10)"), ("held-out latent", "held-out latent (6)"), ("well-specified", "well-specified (6)"), ("queue-reactive", "queue-reactive (10)")]
    fig, axes = plt.subplots(1, 4, figsize=(WIDE, 1.65))
    for ax, (g, title) in zip(axes, fams):
        d = b[b.group == g].sort_values("seeds")
        ax.axhline(d["always TWAP"].iloc[0], color=TWAP_C, ls="--", lw=0.9, label="always TWAP")
        for c, lab, colr in (("oracle", "true generator", TRUE_C), ("single candidate", "fitted candidate", FIT_C), ("ensemble", "candidates' ensemble", ENS_C)):
            ax.plot(d.seeds, d[c], "-o", ms=2.2, color=colr, label=lab)
        ax.set_xscale("log"); ax.set_xticks([5, 10, 30, 100]); ax.set_xticklabels(["5", "10", "30", "100"])
        ax.set_title(title, loc="left"); ax.set_ylim(bottom=0)
    axes[0].set_ylabel("regret (bp)")
    fig.supxlabel("simulation runs per decision", fontsize=7, y=0.13)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, handlelength=1.4)
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=1.0)
    save(fig, "f06_budget.pdf")


def f07_removed():
    rm = pd.read_csv(RES / "addendum9" / "removed_mechanism.csv")
    sims = (("oracle", "true generator", TRUE_C), ("oracle-no-fund", "− anchoring", C["vermillion"]),
            ("oracle-no-trend", "− trend followers", C["blue"]), ("oracle-no-withdraw", "− withdrawal", C["purple"]))
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.7))
    for ax, col, ylab in ((axes[0], "regret", "regret (bp)"), (axes[1], "picks true best", "share choosing the true best")):
        m = rm.groupby(["simulator", "seeds"])[col].mean().unstack(0)
        for s, lab, colr in sims:
            ax.plot(m.index, m[s], "-o", ms=2.2, color=colr, label=lab)
        ax.set_xscale("log"); ax.set_xticks([10, 30, 100, 300]); ax.set_xticklabels(["10", "30", "100", "300"])
        ax.set_ylabel(ylab); ax.set_ylim(bottom=0)
    axes[1].set_ylim(0, 1)
    fig.supxlabel("simulation runs per decision", fontsize=7, y=0.13)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, handlelength=1.1, columnspacing=0.6)
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=1.2)
    save(fig, "f07_removed.pdf")


def f08_matched_long():
    t = pd.read_csv(RES / "addendum8" / "matched_mechanisms.csv")
    lt = pd.read_csv(RES / "addendum8" / "long_task.csv")
    knobs = [("join", "queue\njoining"), ("theta", "queue\nresilience"), ("fund", "anchoring"), ("withdraw", "withdrawal"),
             ("trend", "trend\nfollowers"), ("flow_halflife", "flow\nmemory")]
    designs = [("h_k1", "Hawkes h_k1", C["blue"]), ("h_c_f_m_k1", "Hawkes h_c_f_m_k1", C["sky"]), ("abides", "ABIDES", C["orange"]), ("qr", "queue-reactive", C["purple"])]
    twap = {"join": 0.17, "theta": 0.28, "fund": 3.66, "withdraw": 2.11, "trend": 2.17, "flow_halflife": 1.97}  # always-TWAP regret per knob (addendum 8 analysis)
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 1.9), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    w = 0.19
    for i, (k, lab) in enumerate(knobs):
        g = t[t.knob == k].groupby("design").regret.mean()
        for j, (d, dl, colr) in enumerate(designs):
            ax.bar(i + (j - 1.5) * w, g.get(d, np.nan), w * 0.92, color=colr, label=dl if i == 0 else None)
        ax.plot([i - 0.42, i + 0.42], [twap[k]] * 2, color=TWAP_C, lw=1.0, ls="--", label="always TWAP" if i == 0 else None)
    ax.set_xticks(range(len(knobs))); ax.set_xticklabels([k[1] for k in knobs])
    ax.set_ylabel("regret (bp)"); ax.set_title("(a) one mechanism varied over five levels (refitted each time)", loc="left")
    ax.legend(frameon=False, ncol=5, loc="upper left", handlelength=1.0, columnspacing=0.7)
    ax.set_ylim(0, 15)
    ax = axes[1]
    m = lt.groupby("size")[["always TWAP", "oracle", "h_k1", "h_c_f_m_k1", "abides", "qr"]].mean()
    cols = [("always TWAP", TWAP_C), ("oracle", TRUE_C), ("h_k1", C["blue"]), ("h_c_f_m_k1", C["sky"]), ("abides", C["orange"]), ("qr", C["purple"])]
    w = 0.13
    for i, size in enumerate(m.index):
        for j, (c, colr) in enumerate(cols):
            ax.bar(i + (j - 2.5) * w, m.loc[size, c], w * 0.92, color=colr)
    ax.set_xticks(range(len(m.index))); ax.set_xticklabels([f"{s:.0%} of volume" for s in m.index])
    ax.set_title("(b) 30-minute task, held-out markets", loc="left")
    ax.set_ylabel("regret (bp)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=TWAP_C, label="always TWAP"), plt.Rectangle((0, 0), 1, 1, color=TRUE_C, label="true generator")],
              frameon=False, loc="upper left", handlelength=1.0)
    fig.tight_layout(w_pad=1.5)
    save(fig, "f08_matched_long.pdf")


# --------------------------------------------------------------------------------------------- 9 external validity
def f09_nasdaq():
    mv = pd.read_csv(RES / "addendum9" / "mechanism_validation.csv")
    probes = [json.loads(p.read_text()) for p in sorted((RES / "extvalid" / "probe").glob("*.json"))]
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.0))
    ax = axes[0]
    fams = ["real Nasdaq", "queue-reactive", "agent-mix", "held-out latent", "Hawkes-built"]
    fc = {"real Nasdaq": C["black"], "queue-reactive": C["purple"], "agent-mix": C["vermillion"], "held-out latent": C["blue"], "Hawkes-built": C["sky"]}
    present = [f for f in fams if f in set(mv.family)]
    for i, f in enumerate(present):
        v = mv[mv.family == f]["R100/R1"].astype(float).to_numpy()
        v = v[np.isfinite(v) & (v > 0)]
        ax.scatter(np.full(len(v), i) + rng.uniform(-0.15, 0.15, len(v)), v, s=9, color=fc[f], alpha=0.8, edgecolor="white", lw=0.4)
        if len(v):
            ax.plot([i - 0.3, i + 0.3], [np.median(v)] * 2, color=fc[f], lw=1.2)
    ax.set_yscale("log"); ax.set_xticks(range(len(present))); ax.set_xticklabels([p.replace(" ", "\n", 1) for p in present])
    ax.set_ylabel("R(100) / R(1)"); ax.set_title("(a) persistence of the price response to trades", loc="left")
    ax.axhspan(1.0, 3.5, color=C["light"], alpha=0.6, lw=0, zorder=0)
    ax = axes[1]
    for fam, colr, lab in (("EVl", C["blue"], "latent (widened ranges)"), ("EVa", C["vermillion"], "agent-mix (widened ranges)")):
        pts = [(p.get("R100_over_R1"), p.get("exponent")) for p in probes if p["name"].startswith(fam)]
        pts = np.array([(r, e) for r, e in pts if r is not None and e is not None and np.isfinite(r) and np.isfinite(e) and r > 0], float)
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=6, color=colr, alpha=0.55, lw=0, label=f"{lab}: {len(pts)} of 200 with finite statistics")
    ax.add_patch(Rectangle((1.0, 0.25), 2.5, 0.4, fill=False, ec=C["black"], lw=1.0, ls="--"))
    ax.add_patch(Rectangle((1.74, 0.33), 2.14 - 1.74, 0.10, color=C["black"], alpha=0.85, lw=0))
    ax.text(1.05, 0.67, "acceptance box", fontsize=5.8)
    ax.text(2.3, 0.28, "Nasdaq", fontsize=5.8, color=C["black"])
    ax.set_xscale("log"); ax.set_xlabel("R(100) / R(1)"); ax.set_ylabel("impact exponent")
    ax.set_ylim(-0.2, 2.0)
    ax.set_title("(b) external-validity screen: 400 draws, none accepted", loc="left")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower right", bbox_to_anchor=(0.99, -0.01), ncol=2, frameon=False, markerscale=1.8, columnspacing=1.2)
    fig.tight_layout(w_pad=2.0, rect=(0, 0.09, 1, 1))
    save(fig, "f09_nasdaq.pdf")


# --------------------------------------------------------------------------------------------- 10-13 validation
def f10_identifiability():
    t = pd.read_csv(RES / "addendum10" / "identifiability_pairs.csv")
    t3 = t[t.hours == 3]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.7), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    bins = np.linspace(0.5, 1.0, 26)
    for flag, colr, lab in ((True, C["vermillion"], "need different strategies"), (False, C["grey"], "same strategy")):
        ax.hist(t3[t3.decision_relevant == flag].auc, bins=bins, color=colr, alpha=0.7, label=lab)
    ax.axvline(0.65, color=C["black"], lw=0.8, ls="--")
    ax.set_xlabel("classifier AUC (six episodes)"); ax.set_ylabel("market pairs")
    ax.legend(frameon=False, loc="center left", handlelength=1.0, fontsize=5.8)
    ax = axes[1]
    labs = []
    for i, k in enumerate(("fund", "trend", "withdraw", "limit")):
        cols = [f"d_{x}" for x in ("fund", "trend", "withdraw", "limit")]
        one = t3[(t3[cols].sum(axis=1) == 1) & t3[f"d_{k}"]]
        ax.barh(i, one.equivalent.mean() * 100, color=C["blue"], height=0.6)
        labs.append({"fund": "anchoring", "trend": "trend", "withdraw": "withdrawal", "limit": "replenishment"}[k])
    ax.set_yticks(range(4)); ax.set_yticklabels(labs); ax.invert_yaxis(); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("% indistinguishable")
    ax.set_title("one mechanism differs", loc="left", fontsize=6.5)
    fig.tight_layout(w_pad=1.0)
    save(fig, "f10_identifiability.pdf")


def f11_dev():
    t = pd.read_csv(RES / "addendum10" / "dev_fourway.csv")
    arms = [("oracle", "true generator", TRUE_C), ("always TWAP", "always TWAP", TWAP_C), ("frozen rule (design set D)", "frozen trust rule", C["purple"]),
            ("corrected", "corrected Hawkes", C["green"]), ("original h_k1", "original Hawkes h_k1", C["blue"]),
            ("recalibrated h_k1", "recalibrated h_k1 (24 ep.)", C["sky"]), ("original h_c_f_m_k1", "original Hawkes h_c_f_m_k1", C["blue"]),
            ("recalibrated h_c_f_m_k1", "recalibrated h_c_f_m_k1", C["sky"]), ("compound Hawkes", "compound Hawkes", C["orange"])]
    per = t.groupby(["arm", "world", "core"]).regret.mean().reset_index()
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    for k, (a, lab, colr) in enumerate(arms):
        for j, (sub, mk) in enumerate(((per.core, "o"), (per.world.notna(), "s"))):
            v = per[(per.arm == a) & sub].regret
            if len(v) < 3:
                continue
            e, lo, hi = boot_ci(v)
            y = k + (j - 0.5) * 0.3
            ax.plot([lo, hi], [y, y], color=colr, lw=1.2, alpha=1.0 if j == 0 else 0.55)
            ax.plot([e], [y], mk, ms=3, color=colr, mec="white", mew=0.5, alpha=1.0 if j == 0 else 0.55)
    ax.set_yticks(range(len(arms))); ax.set_yticklabels([a[1] for a in arms]); ax.invert_yaxis(); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("regret (bp), development markets")
    ax.plot([], [], "o-", color=C["grey"], ms=3, label="16 core markets"); ax.plot([], [], "s-", color=C["grey"], ms=3, alpha=0.55, label="all 42")
    ax.legend(frameon=False, loc="upper right", handlelength=1.2)
    save(fig, "f11_dev.pdf")


def f12_testb():
    t = pd.read_csv(RES / "addendum10" / "test_b.csv")
    arms = [("no-simulator", "no-simulator rule", C["grey"]), ("always TWAP", "always TWAP", TWAP_C), ("rule", "frozen trust rule", C["purple"]),
            ("corrected", "corrected Hawkes", C["green"]), ("original h_c_f_m_k1", "original Hawkes", C["blue"]), ("compound Hawkes", "compound Hawkes", C["orange"])]
    per = t.groupby(["family", "arm", "world"]).regret.mean().reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 1.5), sharey=True)
    for ax, fam in zip(axes, ["agent-mix", "latent", "queue-reactive"]):
        for k, (a, _, colr) in enumerate(arms):
            dot(ax, k, *boot_ci(per[(per.family == fam) & (per.arm == a)].regret), colr)
        ax.axvline(0, color=C["black"], lw=0.5)
        ax.set_title(f"{fam} (16 markets)", loc="left"); ax.set_xlabel("cross-fitted regret (bp)"); ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(arms))); axes[0].set_yticklabels([a[1] for a in arms]); axes[0].invert_yaxis()
    fig.tight_layout(w_pad=0.6)
    save(fig, "f12_testb.pdf")


def f13_trades():
    t = pd.read_csv(RES / "addendum11" / "trades_comparison.csv")
    g = pd.read_csv(RES / "addendum11" / "trades_gains.csv")
    designs = [("oracle", "true generator", TRUE_C), ("always TWAP", "always TWAP", TWAP_C), ("h_k1_r24", "recalibrated h_k1", C["sky"]),
               ("chawkes", "compound Hawkes", C["orange"]), ("h_anchor", "corrected Hawkes", C["green"]), ("abides", "ABIDES", C["yellow"]),
               ("h_c_f_m_k1", "Hawkes h_c_f_m_k1", C["blue"]), ("TRADES", "TRADES", C["vermillion"])]
    markets = [("R1a_qr_resilient", "R1a queue-reactive"), ("R2a_am_anchored", "R2a agent-mix"), ("W6_hcfm_R2a", "W6 Hawkes-built")]
    t = t[t.seeds.astype(str).isin(["-", "20"])]
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 1.8), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    w = 0.1
    for i, (m, _) in enumerate(markets):
        for j, (d, lab, colr) in enumerate(designs):
            r = t[(t.market == m) & (t.design == d)]
            if len(r):
                ax.bar(i + (j - 3.5) * w, max(float(r.regret.iloc[0]), 0.08), w * 0.92, color=colr, label=lab if i == 0 else None,
                       hatch="///" if d == "TRADES" else None, ec="white", lw=0.3)
    ax.set_xticks(range(3)); ax.set_xticklabels([m[1] for m in markets]); ax.set_ylabel("regret (bp)")
    ax.set_title("(a) four schedules at 15%, 20 runs per schedule", loc="left")
    ax.legend(frameon=False, ncol=4, loc="upper left", handlelength=1.0, columnspacing=0.6, fontsize=5.8)
    ax.set_ylim(0, 33)
    ax = axes[1]
    e = g[g.seeds == 20].assign(abs_error=lambda x: x.error.abs()).groupby("design").abs_error.mean()
    order = [d for d in ("oracle", "h_k1_r24", "chawkes", "h_anchor", "h_c_f_m_k1", "abides", "TRADES") if d in e.index]
    lab = {d[0]: d[1] for d in designs}
    col = {d[0]: d[2] for d in designs}
    ax.barh(range(len(order)), [e[d] for d in order], color=[col[d] for d in order], height=0.6)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([lab[d] for d in order]); ax.invert_yaxis(); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("mean |error| in predicted gain over TWAP (bp)")
    ax.set_title("(b) accuracy of predicted gains", loc="left")
    fig.tight_layout(w_pad=1.5)
    save(fig, "f13_trades.pdf")


# --------------------------------------------------------------------------------------------- 14 own executions
def f14_own():
    from simrel.experiments import goal2_reliability as R
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 1.85), gridspec_kw={"width_ratios": [1, 1, 1]})
    for ax, (fn, title, keep) in zip(axes[:2], (("own_execution.csv", "(a) development, agent-mix (22)", "dev"),
                                                 ("own_execution_test_a.csv", "(b) Test A, agent-mix (5)", "testa"))):
        t = pd.read_csv(RES / "exploratory" / fn)
        t = t[(t.family == "agent-mix") & (t.world.isin(R.dev_markets() if keep == "dev" else R.TEST_A))]
        per = t.groupby(["rule", "n", "world"]).regret.mean().reset_index()
        tw = boot_ci(per[per.rule == "always TWAP"].regret)
        ax.axhspan(tw[1], tw[2], color=C["grey"], alpha=0.15, lw=0)
        ax.axhline(tw[0], color=TWAP_C, ls="--", lw=0.9, label="always TWAP")
        for rule, lab, colr in (("own data", "own executions", C["blue"]), ("own data, gated", "own executions, gated", C["sky"]),
                                ("hybrid (ensemble)", "with simulator prior", C["vermillion"])):
            gg = per[per.rule == rule]
            ns = sorted(gg.n.unique())
            st = [boot_ci(gg[gg.n == n].regret) for n in ns]
            if rule != "own data, gated":
                ax.fill_between(ns, [s[1] for s in st], [s[2] for s in st], color=colr, alpha=0.15, lw=0)
            ax.plot(ns, [s[0] for s in st], "-o", ms=2.2, color=colr, label=lab)
        ax.set_xscale("log"); ax.set_xticks([2, 5, 10, 20, 50, 100]); ax.set_xticklabels(["2", "5", "10", "20", "50", "100"])
        ax.set_xlabel("own executions per strategy"); ax.set_title(title, loc="left")
    axes[0].set_ylabel("regret (bp)")
    ax = axes[2]
    lr = pd.read_csv(RES / "audit" / "learners.csv")
    for st, colr in (("development", C["purple"]), ("Test A", C["grey"])):
        m = lr[lr.set == st].groupby("N")[["successive halving", "always TWAP"]].mean()
        ax.plot(m.index, m["successive halving"], "-", marker="o", ms=2.2, color=colr, label=f"successive halving ({st})")
        ax.plot(m.index, m["always TWAP"], "--", color=colr, lw=0.9, label=f"always TWAP ({st})")
    ax.set_xticks([120, 600, 1200, 1800]); ax.set_xticklabels(["120", "600", "1200", "1800"])
    ax.set_xlabel("total own executions (12 strategies)"); ax.set_title("(c) bandit baseline, agent-mix", loc="left")
    h, l = axes[0].get_legend_handles_labels()
    h2, l2 = ax.get_legend_handles_labels()
    fig.legend(h + h2, l + l2, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02), handlelength=1.4, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=1.2)
    save(fig, "f14_own.pdf")


if __name__ == "__main__":
    for f in (f01_design, f02_goal1, f03_goal1_mechanism, f04_measures, f05_curse, f06_budget, f07_removed, f08_matched_long,
              f09_nasdaq, f10_identifiability, f11_dev, f12_testb, f13_trades, f14_own):
        f()
    print(sorted(p.name for p in FIG.glob("*.pdf")))
