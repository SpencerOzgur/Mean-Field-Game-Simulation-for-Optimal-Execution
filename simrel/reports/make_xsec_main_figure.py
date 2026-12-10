"""Exploratory figure after the single pre-registered TAQ cross-section run: fig_xsec_main.pdf (two panels).

(a) stock-level 30 s S4 (lot 1, ticks), all exchanges (C-filtered), with the families' 30 s S4 in ticks (lot 1);
(b) the same stocks' 30 s S4 in bp, whole day (filled) and 09:45 to 10:15 (step), with the families' lot-1 values in bp.

Inputs: results/simrel/goal2/taq_xsec/stocks.csv (commit ee30c12), results/simrel/goal2/taq_xsec_exploratory/tod_stocks.csv
(commit 11d4ab9), results/simrel/goal2/reversal_check/horizons.csv. Writes fig_xsec_main.pdf and fig_xsec_main_values.csv to
results/simrel/goal2/taq_xsec_exploratory/; fig_xsec_primary.pdf is left as committed.

Usage: python simrel/reports/make_xsec_main_figure.py [png_path]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simrel" / "reports"))
import paper_style as ps  # noqa: E402

RUN = ROOT / "results" / "simrel" / "goal2" / "taq_xsec"
EXP = ROOT / "results" / "simrel" / "goal2" / "taq_xsec_exploratory"
HORIZONS = ROOT / "results" / "simrel" / "goal2" / "reversal_check" / "horizons.csv"
FAMILIES = ["agent-mix", "latent", "queue-reactive"]
VARIANT, H = "C-filtered", 30
BIN_T, BIN_BP = 0.02, 0.05
HEADROOM = 1.75  # the vertical family labels sit above the tallest bar


def family_values() -> pd.DataFrame:
    h = pd.read_csv(HORIZONS, float_precision="round_trip")
    h = h[(h["side"] == "simulated") & (h["horizon_s"] == H)].set_index("unit")
    return pd.DataFrame({"ticks": h.loc[FAMILIES, "S4_lot1_both_ticks"], "bp": h.loc[FAMILIES, "S4_lot1_both"]})


def edges(lo: float, hi: float, w: float) -> np.ndarray:
    return np.arange(np.floor(lo / w) * w, np.ceil(hi / w) * w + w / 2, w)


def label_lines(ax, fam: pd.DataFrame, col: str, ymax: float) -> list:
    """Dashed family lines above the bars, each labelled next to the line (staggered heights so labels never collide)."""
    texts = []
    side = {"agent-mix": "left", "latent": "right", "queue-reactive": "right"}  # agent-mix to the left of its line, others to the right
    for f in FAMILIES:
        sp = ps.FAMILY[f]
        x = float(fam.loc[f, col])
        ax.axvline(x, color=sp["color"], ls="--", lw=1.3, zorder=5)
        off = -2 if side[f] == "left" else 2
        t = ax.annotate(sp["label"], xy=(x, ymax), xytext=(off, -3), textcoords="offset points", rotation=90, color=sp["color"],
                        fontsize=ps.TICK_PT, ha="right" if side[f] == "left" else "left", va="top", zorder=6,
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
        texts.append(t)
    return texts


def main(png: str | None = None) -> int:
    st = pd.read_csv(RUN / "stocks.csv", float_precision="round_trip")
    st = st[(st["variant"] == VARIANT) & st["retained"]].set_index("permno")
    tod = pd.read_csv(EXP / "tod_stocks.csv", float_precision="round_trip")
    tod = tod[tod["variant"] == VARIANT].set_index("permno")
    assert len(st) == 439 and set(st.index) == set(tod.index)
    fam = family_values()
    rows = []

    s_t = st["S4_30_t"].to_numpy(float)
    s_bp = st["S4_30_bp"].to_numpy(float)
    s_op = tod.loc[st.index, "S4_open_bp"].to_numpy(float)
    assert np.isfinite(s_t).all() and np.isfinite(s_bp).all() and np.isfinite(s_op).all()

    # (a) ticks: full range of stocks and families, no clipping
    ea = edges(min(s_t.min(), fam["ticks"].min()), max(s_t.max(), fam["ticks"].max()), BIN_T)
    ca, _ = np.histogram(s_t, ea)
    assert ca.sum() == len(s_t)
    # (b) bp: axis covers the families and the 1st to 99th percentile of each plotted series
    lo = min(fam["bp"].min(), np.percentile(s_bp, 1), np.percentile(s_op, 1))
    hi = max(fam["bp"].max(), np.percentile(s_bp, 99), np.percentile(s_op, 99), 0.0)
    eb = edges(lo - 3 * BIN_BP, hi, BIN_BP)  # three bins of room for the agent-mix label left of its line
    cb, _ = np.histogram(s_bp, eb)
    co, _ = np.histogram(s_op, eb)

    for panel, series, e, c in (("a", "whole day, ticks", ea, ca), ("b", "whole day, bp", eb, cb), ("b", "09:45-10:15, bp", eb, co)):
        for i in range(len(c)):
            rows.append({"panel": panel, "kind": "histogram bin", "series": series, "x_lo": e[i], "x_hi": e[i + 1], "value": int(c[i]), "note": ""})
    for f in FAMILIES:
        rows.append({"panel": "a", "kind": "family line", "series": f, "x_lo": fam.loc[f, "ticks"], "x_hi": fam.loc[f, "ticks"], "value": np.nan,
                     "note": "S4_lot1_both_ticks, 30 s, horizons.csv"})
        rows.append({"panel": "b", "kind": "family line", "series": f, "x_lo": fam.loc[f, "bp"], "x_hi": fam.loc[f, "bp"], "value": np.nan,
                     "note": "S4_lot1_both (bp), 30 s, horizons.csv"})
    rows.append({"panel": "a", "kind": "stocks", "series": "whole day, ticks", "x_lo": ea[0], "x_hi": ea[-1], "value": len(s_t),
                 "note": "all 439 stocks inside the axis range (no clipping)"})
    for series, v, c in (("whole day, bp", s_bp, cb), ("09:45-10:15, bp", s_op, co)):
        below, above = int((v < eb[0]).sum()), int((v >= eb[-1]).sum())
        assert below + above + c.sum() == len(v)
        rows.append({"panel": "b", "kind": "stocks outside axis", "series": series, "x_lo": eb[0], "x_hi": eb[-1], "value": below + above,
                     "note": f"{below} below the axis minimum, {above} above the axis maximum; not drawn (of {len(v)} stocks)"})
    V = pd.DataFrame(rows)
    V.to_csv(EXP / "fig_xsec_main_values.csv", index=False)

    fig, (a, b) = ps.figure(ps.FULL, 2.6, 1, 2)
    a.hist(s_t, ea, color=ps.GREY, edgecolor="white", lw=0.3, zorder=2)
    ps.style_axes(a, grid="y", zero="x")
    a.set_xlim(ea[0], ea[-1])
    ymax_a = ca.max() * HEADROOM
    a.set_ylim(0, ymax_a)
    ta = label_lines(a, fam, "ticks", ymax_a)
    a.set_xlabel("impact-free gap S4 at 30 s (ticks)")
    a.set_ylabel("number of stocks")
    ps.panel(a, "a", f"Ticks (pre-registered), all exchanges, {len(s_t)} stocks")

    b.hist(s_bp, eb, color=ps.GREY, edgecolor="white", lw=0.3, zorder=2, label="whole day")
    b.hist(s_op, eb, histtype="step", color=ps.BLACK, lw=1.0, zorder=3, label="09:45–10:15")
    ps.style_axes(b, grid="y", zero="x")
    b.set_xlim(eb[0], eb[-1])
    ymax_b = max(cb.max(), co.max()) * HEADROOM
    b.set_ylim(0, ymax_b)
    tb = label_lines(b, fam, "bp", ymax_b)
    b.set_xlabel("impact-free gap S4 at 30 s (bp)")
    b.set_ylabel("number of stocks")
    ps.panel(b, "b", "Basis points, all exchanges")
    import matplotlib.transforms as mtr
    b.legend(loc="upper left", bbox_to_anchor=(float(fam.loc["latent", "bp"]) + 0.03, 0.52), borderaxespad=0.0, handlelength=1.2,
             handletextpad=0.4, bbox_transform=mtr.blended_transform_factory(b.transData, b.transAxes))  # between latent and queue-reactive
    fig.tight_layout()

    # overlap check: family labels against each other, the legend and the axes area
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bars = {a: [(ea, ca)], b: [(eb, cb), (eb, co)]}
    for ax, ts in ((a, ta), (b, tb)):
        boxes = [t.get_window_extent(r) for t in ts]
        axb = ax.get_window_extent(r)
        for i in range(len(boxes)):
            assert axb.x0 - 1 <= boxes[i].x0 and boxes[i].x1 <= axb.x1 + 1, f"label {ts[i].get_text()} leaves the axes"
            for j in range(i + 1, len(boxes)):
                assert not boxes[i].overlaps(boxes[j]), f"labels overlap: {ts[i].get_text()} / {ts[j].get_text()}"
        to_data = ax.transData.inverted()
        for t, bx in zip(ts, boxes):  # label above every bar it spans (all plotted series)
            (x0, y0), (x1, _) = to_data.transform([(bx.x0, bx.y0), (bx.x1, bx.y1)])
            for e, c in bars[ax]:
                hit = (e[1:] > x0) & (e[:-1] < x1)
                top = c[hit].max() if hit.any() else 0
                assert y0 > top, f"label {t.get_text()} covers a bar ({top} stocks, label bottom {y0:.1f})"
        leg = ax.get_legend()
        if leg:
            lb = leg.get_window_extent(r)
            for t, bx in zip(ts, boxes):
                assert not lb.overlaps(bx), f"legend overlaps {t.get_text()}"
            (lx0, ly0), (lx1, _) = to_data.transform([(lb.x0, lb.y0), (lb.x1, lb.y1)])
            for f in FAMILIES:
                xf = float(fam.loc[f, "ticks" if ax is a else "bp"])
                assert not lx0 <= xf <= lx1, f"legend crosses the {f} line"
            for e, c in bars[ax]:
                hit = (e[1:] > lx0) & (e[:-1] < lx1)
                assert ly0 > (c[hit].max() if hit.any() else 0), "legend covers bars"
    if png:
        fig.savefig(png, dpi=220)
    ps.save(fig, EXP / "fig_xsec_main.pdf")
    print(V[V["kind"] != "histogram bin"].to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
