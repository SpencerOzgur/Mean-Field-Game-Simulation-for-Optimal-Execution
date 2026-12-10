"""
Single source of style for every paper figure (imported by make_paper_figures.py).

Sizes are final journal sizes in inches: figures are saved at exactly this size (no bbox cropping), so LaTeX
includes them at 100% with width=\\linewidth / \\textwidth and no rescaling of fonts.

Colour: Okabe-Ito, one fixed mapping in every figure, always paired with a marker or line style.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# ------------------------------------------------------------------ sizes (inches)
FULL = 6.0
HALF = 3.0
TWO_THIRDS = 4.0

# ------------------------------------------------------------------ type sizes (pt)
LABEL_PT = 9  # axis labels
TICK_PT = 8  # tick labels, legends, in-axes annotations
TITLE_PT = 9  # panel titles and panel letters
MIN_PT = 7  # nothing smaller at final size (enforced in save())

# ------------------------------------------------------------------ palette (Okabe-Ito)
BLACK, ORANGE, SKY, GREEN = "#000000", "#E69F00", "#56B4E9", "#009E73"
BLUE, VERMILLION, PURPLE, GREY = "#0072B2", "#D55E00", "#CC79A7", "#999999"
BROWN = "#8C6D31"  # CSCO, as in the reversal-horizons figure
INK, MUTED, GRIDC = "#1f1f1f", "#4d4d4d", "#b3b3b3"

# decision makers: key -> dict(label, color, marker, ls)
DM = {
    "always TWAP": dict(label="always TWAP", color=BLACK, marker="s", ls="--"),
    "oracle": dict(label="true generator", color=GREEN, marker="o", ls="-"),
    "single candidate": dict(label="single candidate", color=VERMILLION, marker="^", ls="-"),
    "ensemble": dict(label="ensemble", color=BLUE, marker="D", ls="-"),
    "rule": dict(label="frozen trust rule", color=PURPLE, marker="v", ls="-"),
    "no-simulator": dict(label="no-simulator rule", color=GREY, marker="X", ls="-"),
    "corrected": dict(label="corrected Hawkes", color=ORANGE, marker="D", ls="-"),
    "original Hawkes": dict(label="original Hawkes", color=ORANGE, marker="o", ls="-"),
    "compound Hawkes": dict(label="compound Hawkes", color=ORANGE, marker="^", ls="-"),
    # not decision makers of Goal 2, but fixed here so every figure agrees
    "ABIDES original": dict(label="original ABIDES", color=SKY, marker="s", ls="-"),
}

# market families and real stocks: key -> dict(label, color, marker, ls)
FAMILY = {
    "agent-mix": dict(label="agent-mix", color=BLUE, marker="o", ls="-"),
    "latent": dict(label="latent", color=GREEN, marker="s", ls="-"),
    "held-out latent": dict(label="held-out latent", color=GREEN, marker="s", ls="-"),
    "queue-reactive": dict(label="queue-reactive", color=SKY, marker="^", ls="-"),
    "well-specified": dict(label="well-specified", color=ORANGE, marker="D", ls="-"),
    "INTC": dict(label="INTC", color=VERMILLION, marker="v", ls="--"),
    "CSCO": dict(label="CSCO", color=BROWN, marker="h", ls="--"),
    "MSFT": dict(label="MSFT", color=PURPLE, marker="p", ls="--"),
}

# removed-mechanism variants of the true generator (appear only in fig_structural (b))
ABLATION = {
    "oracle": dict(label="full generator", color=GREEN, marker="o", ls="-"),
    "oracle-no-fund": dict(label="− fundamental anchoring", color=ORANGE, marker="v", ls="--"),
    "oracle-no-trend": dict(label="− trend followers", color=SKY, marker="^", ls="--"),
    "oracle-no-withdraw": dict(label="− liquidity withdrawal", color=PURPLE, marker="s", ls="--"),
}

BAND_ALPHA = 0.18
MS = 4.0  # marker size for points with error bars
MS_LINE = 3.5  # marker size on connected lines
LW = 1.3
CAPSIZE = 2.0

RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIX Two Text", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.unicode_minus": True,
    "font.size": TICK_PT,
    "axes.labelsize": LABEL_PT,
    "axes.titlesize": TITLE_PT,
    "xtick.labelsize": TICK_PT,
    "ytick.labelsize": TICK_PT,
    "legend.fontsize": TICK_PT,
    "legend.frameon": False,
    "legend.handlelength": 1.8,
    "legend.borderaxespad": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.axisbelow": True,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.color": INK,
    "ytick.color": INK,
    "lines.linewidth": LW,
    "lines.markersize": MS,
    "errorbar.capsize": CAPSIZE,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": None,
    "figure.dpi": 100,
}
plt.rcParams.update(RC)


def figure(width: float, height: float, nrows: int = 1, ncols: int = 1, **kw):
    return plt.subplots(nrows, ncols, figsize=(width, height), **kw)


def style_axes(ax, grid: str = "y", zero: str | None = None) -> None:
    """Left/bottom spines, light gridlines on the value axis behind the data, optional zero reference line."""
    if grid:
        ax.grid(axis=grid, alpha=0.3, lw=0.5, color="0.5")
    if zero == "y":
        ax.axhline(0, color=MUTED, lw=0.6, zorder=1)
    elif zero == "x":
        ax.axvline(0, color=MUTED, lw=0.6, zorder=1)


def panel(ax, letter: str, title: str = "", pad_pt: float = 5.0) -> None:
    """Bold (a) at the top-left of the axes, short title right after it (same baseline)."""
    fig = ax.figure
    t = ax.annotate(f"({letter})", xy=(0, 1), xycoords="axes fraction", xytext=(0, pad_pt), textcoords="offset points",
                    fontsize=TITLE_PT, fontweight="bold", ha="left", va="baseline", color=INK, annotation_clip=False)
    if title:
        w_pt = t.get_window_extent(fig.canvas.get_renderer()).width * 72.0 / fig.dpi
        ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(w_pt + 3.5, pad_pt), textcoords="offset points",
                    fontsize=TITLE_PT, ha="left", va="baseline", color=INK, annotation_clip=False)


def band(ax, x, lo, hi, color: str, outline: bool = False, zorder: float = 1.5) -> None:
    """95% interval for a curve: filled band, or dashed outline only for the less important of two overlapping bands."""
    if outline:
        ax.plot(x, lo, color=color, lw=0.7, ls=(0, (3, 2)), alpha=0.9, zorder=zorder)
        ax.plot(x, hi, color=color, lw=0.7, ls=(0, (3, 2)), alpha=0.9, zorder=zorder)
    else:
        ax.fill_between(x, lo, hi, color=color, alpha=BAND_ALPHA, lw=0, zorder=zorder)


def point(ax, x, y, lo, hi, spec: dict, horizontal: bool = True, label: str | None = None, ms: float = MS, zorder: float = 3) -> None:
    """Point estimate with a 95% error bar and small caps. horizontal=True: interval along x."""
    x, y, lo, hi = map(np.atleast_1d, (x, y, lo, hi))
    mec, mew = ("white", 0.5) if spec["marker"] not in ("X", "P") else (spec["color"], 0.3)  # crosses lose their body to a white edge
    if horizontal:
        err = np.vstack([x - lo, hi - x])
        ax.errorbar(x, y, xerr=err, fmt=spec["marker"], color=spec["color"], ms=ms, mec=mec, mew=mew, elinewidth=1.0,
                    capsize=CAPSIZE, capthick=0.8, label=label, zorder=zorder)
    else:
        err = np.vstack([y - lo, hi - y])
        ax.errorbar(x, y, yerr=err, fmt=spec["marker"], color=spec["color"], ms=ms, mec=mec, mew=mew, elinewidth=1.0,
                    capsize=CAPSIZE, capthick=0.8, label=label, zorder=zorder)


def log_seeds(ax, ticks) -> None:
    ax.set_xscale("log")
    ax.set_xticks(list(ticks), [str(t) for t in ticks])
    ax.minorticks_off()


def min_font_pt(fig) -> float:
    sizes = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    return min(sizes) if sizes else float("inf")


def save(fig, path: Path) -> None:
    """Save at exactly the figure size (vector PDF). Refuses text below MIN_PT."""
    m = min_font_pt(fig)
    assert m >= MIN_PT, f"{path.name}: text at {m} pt < {MIN_PT} pt"
    fig.savefig(path, format="pdf")
    plt.close(fig)
