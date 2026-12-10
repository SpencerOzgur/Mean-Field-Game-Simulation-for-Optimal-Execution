"""Exploratory figure after the single pre-registered TAQ cross-section run: fig_xsec_persistence_main.pdf (two panels).

From the committed addendum-1 outputs only (no recomputation): results/simrel/goal2/taq_xsec/addendum1_stocks.csv and
addendum1_families.csv (commit ee30c12); 30 s bins, pairs within 600 s windows (addendum 2), lags 30, 60, 150, 300 s.
(a) sign autocorrelation C(l); (b) response normalised by its own value at 30 s, R(l) / R(30 s).
Writes fig_xsec_persistence_main.pdf and fig_xsec_persistence_main_values.csv to results/simrel/goal2/taq_xsec_exploratory/.

Usage: python simrel/reports/make_xsec_persistence_figure.py [png_path]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simrel" / "reports"))
import paper_style as ps  # noqa: E402

RUN = ROOT / "results" / "simrel" / "goal2" / "taq_xsec"
EXP = ROOT / "results" / "simrel" / "goal2" / "taq_xsec_exploratory"
FAMILIES = ["agent-mix", "latent", "queue-reactive"]
LAGS = [1, 2, 5, 10]
SECS = np.array(LAGS) * 30
UNSTABLE = "latent"  # R(30 s) = 0.080 ticks, 95% interval [0.035, 0.134]: the normalised curve is unstable
FAM_ALPHA = 0.14
DODGE = {"agent-mix": 0.94, "queue-reactive": 1.06}  # x offsets of the 300 s ratio intervals in (b), log axis


def main(png: str | None = None) -> int:
    st = pd.read_csv(RUN / "addendum1_stocks.csv", float_precision="round_trip")
    st = st[st["variant"] == "C-filtered"]
    fm = pd.read_csv(RUN / "addendum1_families.csv", float_precision="round_trip").set_index("family")
    n = len(st)
    assert n == 439
    rows = []

    # stocks: (a) C(l) across stocks; (b) each stock's own R(l) / R(30 s), then across stocks
    C = np.array([st[f"C{l}_30sw"].to_numpy(float) for l in LAGS]).T
    R = np.array([st[f"R{l}_30sw"].to_numpy(float) for l in LAGS]).T
    assert np.isfinite(C).all() and np.isfinite(R).all() and (R[:, 0] > 0).all()
    Rn = R / R[:, [0]]
    qa = np.percentile(C, [25, 50, 75], axis=0)
    qb = np.percentile(Rn, [25, 50, 75], axis=0)
    for panel, q, what in (("a", qa, "C(l), stocks"), ("b", qb, "R(l)/R(30 s), stocks")):
        for i, s in enumerate(SECS):
            rows.append({"panel": panel, "series": "all exchanges (C-filtered), 439 stocks", "lag_s": s, "value": q[1, i], "lo": q[0, i], "hi": q[2, i],
                         "band": "interquartile range across stocks", "note": what + ("; each stock divided by its own R(30 s), then median and quartiles"
                                                                                      if panel == "b" else "")})

    # families
    fam = {}
    for f in FAMILIES:
        r = fm.loc[f]
        c = np.array([r[f"C{l}_30sw"] for l in LAGS])
        clo = np.array([r[f"C{l}_30sw_lo"] for l in LAGS])
        chi = np.array([r[f"C{l}_30sw_hi"] for l in LAGS])
        rr = np.array([r[f"R{l}_30sw"] for l in LAGS])
        rn = rr / rr[0]
        assert np.isclose(rn[-1], r["R10_R1_30sw"], rtol=1e-12)
        fam[f] = dict(c=c, clo=clo, chi=chi, rn=rn, rlo=r["R10_R1_30sw_lo"], rhi=r["R10_R1_30sw_hi"], r1=rr[0], r1lo=r["R1_30sw_lo"], r1hi=r["R1_30sw_hi"])
        for i, s in enumerate(SECS):
            rows.append({"panel": "a", "series": f, "lag_s": s, "value": c[i], "lo": clo[i], "hi": chi[i],
                         "band": "95% interval, markets then episodes (committed)", "note": ""})
        for i, s in enumerate(SECS):
            note = f"R(l)/R(30 s) with R(30 s) = {rr[0]:.6g} ticks [{r['R1_30sw_lo']:.6g}, {r['R1_30sw_hi']:.6g}]"
            lo = hi = np.nan
            band = "none: the committed outputs hold no interval for R(l)/R(30 s) at this lag"
            if s == 300:
                lo, hi = r["R10_R1_30sw_lo"], r["R10_R1_30sw_hi"]
                band = "95% interval of R10/R1 (committed addendum1_families.csv)"
            if s == 30:
                band = "1 by construction"
            if f == UNSTABLE:
                note += ("; UNSTABLE: R(30 s) is near zero (its interval reaches 0.035), so the normalised curve is dominated by the "
                         "denominator; drawn dashed, and its 300 s interval [" + f"{r['R10_R1_30sw_lo']:.4f}, {r['R10_R1_30sw_hi']:.4f}"
                         + "] is not drawn (it would set the y-axis)")
            rows.append({"panel": "b", "series": f, "lag_s": s, "value": rn[i], "lo": lo, "hi": hi, "band": band, "note": note})

    # ---- figure
    fig, (a, b) = ps.figure(ps.FULL, 3.0, 1, 2)
    lines = {a: [], b: []}
    for ax in (a, b):
        q = qa if ax is a else qb
        ax.fill_between(SECS, q[0], q[2], color=ps.GREY, alpha=0.35, lw=0, zorder=1.5)
        lines[ax].append(ax.plot(SECS, q[1], color=ps.BLACK, marker="o", ms=ps.MS_LINE, lw=ps.LW, zorder=4)[0])
    for f in FAMILIES:
        sp = ps.FAMILY[f]
        d = fam[f]
        a.fill_between(SECS, d["clo"], d["chi"], color=sp["color"], alpha=FAM_ALPHA, lw=0, zorder=1.4)
        lines[a].append(a.plot(SECS, d["c"], color=sp["color"], marker=sp["marker"], ms=ps.MS_LINE, lw=ps.LW, zorder=3)[0])
        ls = "--" if f == UNSTABLE else "-"
        lines[b].append(b.plot(SECS, d["rn"], color=sp["color"], marker=sp["marker"], ms=ps.MS_LINE, lw=ps.LW, ls=ls, zorder=3)[0])
        if f != UNSTABLE:
            x = 300 * DODGE[f]
            b.errorbar([x], [d["rn"][-1]], yerr=[[d["rn"][-1] - d["rlo"]], [d["rhi"] - d["rn"][-1]]], fmt="none", ecolor=sp["color"],
                       elinewidth=1.0, capsize=ps.CAPSIZE, capthick=0.8, zorder=3)
    b.axhline(1.0, color=ps.MUTED, lw=0.8, zorder=1)
    note = b.annotate("latent: R(30 s) near 0,\nratio unstable (dashed)", xy=(150, fam[UNSTABLE]["rn"][2]), xytext=(-6, 4), textcoords="offset points",
                      ha="right", va="bottom", fontsize=ps.TICK_PT, color=ps.FAMILY[UNSTABLE]["color"], zorder=6)
    for ax, letter, title, ylab in ((a, "a", "sign autocorrelation, 30 s bins in 600 s windows", "C(l)"),
                                    (b, "b", "response relative to its 30 s value", "R(l) / R(30 s)")):
        ax.set_xscale("log")
        ax.set_xticks(SECS, [str(s) for s in SECS])
        ax.minorticks_off()
        ax.set_xlim(25, 360)
        ps.style_axes(ax, grid="y", zero="y" if ax is a else None)
        ax.set_xlabel("lag l (s)")
        ax.set_ylabel(ylab)
        ps.panel(ax, letter, title)
    b.set_ylim(0.8, max(4.2, fam[UNSTABLE]["rn"].max() * 1.08))

    h_st = (mpatches.Patch(color=ps.GREY, alpha=0.35, lw=0), lines[a][0])
    handles = [h_st] + [(mpatches.Patch(color=ps.FAMILY[f]["color"], alpha=FAM_ALPHA, lw=0), lines[a][1 + i]) for i, f in enumerate(FAMILIES)]
    labels = ["all exchanges (median, IQR)"] + [f"{ps.FAMILY[f]['label']} (95% CI)" for f in FAMILIES]
    leg = fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), columnspacing=1.2, handletextpad=0.4, handlelength=1.8)
    fig.tight_layout(rect=(0, 0.09, 1, 1))

    # ---- overlap checks: legend outside both axes; the note crosses no line; titles do not touch
    fig.canvas.draw()
    rd = fig.canvas.get_renderer()
    lb = leg.get_window_extent(rd)
    for ax in (a, b):
        assert not lb.overlaps(ax.get_window_extent(rd)), "legend overlaps an axes"
    fb = fig.bbox
    assert lb.x0 >= fb.x0 + 0.05 * fig.dpi and lb.x1 <= fb.x1 - 0.05 * fig.dpi, "legend runs to the figure edge"
    nb = note.get_window_extent(rd)
    for ln in b.get_lines():  # every line in (b), densified in pixel space (straight segments on the log axis)
        pix = ln.get_transform().transform(ln.get_xydata())
        if len(pix) < 2:
            continue
        t = np.linspace(0, len(pix) - 1, 2000)
        dense = np.c_[np.interp(t, np.arange(len(pix)), pix[:, 0]), np.interp(t, np.arange(len(pix)), pix[:, 1])]
        inside = (dense[:, 0] >= nb.x0) & (dense[:, 0] <= nb.x1) & (dense[:, 1] >= nb.y0) & (dense[:, 1] <= nb.y1)
        assert not inside.any(), "the latent note crosses a line"
    assert b.get_window_extent(rd).contains(nb.x0, nb.y0) and b.get_window_extent(rd).contains(nb.x1, nb.y1), "note leaves panel (b)"
    tops = [t.get_window_extent(rd) for ax in (a, b) for t in ax.texts if t is not note]
    for i in range(len(tops)):
        for j in range(i + 1, len(tops)):
            assert not tops[i].overlaps(tops[j]), "panel titles overlap"

    V = pd.DataFrame(rows)
    V.to_csv(EXP / "fig_xsec_persistence_main_values.csv", index=False)
    if png:
        fig.savefig(png, dpi=220)
    ps.save(fig, EXP / "fig_xsec_persistence_main.pdf")
    print(V[V["panel"] == "b"][["series", "lag_s", "value", "lo", "hi"]].to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
