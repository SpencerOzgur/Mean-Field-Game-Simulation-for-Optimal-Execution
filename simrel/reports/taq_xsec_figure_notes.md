# TAQ cross-section: notes on the committed figures (2026-12-10)

Post hoc notes on the three figures committed with the single pre-registered run (commit ee30c12,
results/simrel/goal2/taq_xsec/). The committed figures are not modified.

## Reported mismatch in fig_xsec_drivers.pdf

**Report.** The legend labels of fig_xsec_drivers.pdf were reported not to match the lines: the line at -0.19 (agent-mix's
value) was said to carry queue-reactive's style, and the line at -0.03 agent-mix's label.

**Check.** I ran the committed plotting code, `figures()` in simrel/experiments/taq_xsec_analysis.py, on the committed
CSVs and inspected every line and legend entry of the resulting figures. Each family line is drawn with
`color=ps.FAMILY[f]["color"]`, `label=ps.FAMILY[f]["label"]` and the value `family_points()[(f, 30)]`, all keyed by the
same family name f. The regenerated figures render pixel-identical to the committed PDFs (maximum pixel difference 0 for
all three files), so the result below describes the committed files.

| figure | family | line value (ticks) | colour drawn | colour in its legend entry |
|---|---|---|---|---|
| fig_xsec_drivers.pdf, both panels | agent-mix | -0.1887 (horizontal) | #0072B2 (blue) | #0072B2 |
| | latent | -0.1376 | #009E73 (green) | #009E73 |
| | queue-reactive | -0.0326 | #56B4E9 (sky blue) | #56B4E9 |
| fig_xsec_primary.pdf, both panels | agent-mix | -0.1887 (vertical) | #0072B2 | #0072B2 |
| | latent | -0.1376 | #009E73 | #009E73 |
| | queue-reactive | -0.0326 | #56B4E9 | #56B4E9 |
| fig_xsec_persistence.pdf, panels (c) and (d) | agent-mix | curve | #0072B2 | #0072B2 |
| | latent | curve | #009E73 | #009E73 |
| | queue-reactive | curve | #56B4E9 | #56B4E9 |

Panels (a) and (b) of fig_xsec_persistence.pdf show only the two stock variants (C-filtered black, D vermillion) and no
families.

**Finding.** The colour-to-family mapping is correct in all three figures; the reported mismatch is not confirmed. The
-0.19 line is agent-mix's blue with agent-mix's label, and the -0.03 line is queue-reactive's sky blue with its label.

**Likely sources of the confusion** (real problems with the committed drivers figure, though not a mapping error):

1. The stock points in fig_xsec_drivers.pdf are drawn in `ps.BLUE` (#0072B2), which is agent-mix's colour. Near -0.03
   the dense blue point cloud lies on top of the sky-blue queue-reactive line, so that line reads as agent-mix-blue.
2. Agent-mix (#0072B2) and queue-reactive (#56B4E9) are both blues in the shared Okabe-Ito mapping. They are told apart
   only by lightness, because the family line style in paper_style.py is solid for all three families (`ls="-"`).
3. None of the family lines in the committed figures is dashed, and none is labelled directly; the legend is the only
   key. In fig_xsec_drivers.pdf the legend appears in panel (b) only.

The exploratory figures fig_xsec_main.pdf and fig_xsec_persistence_main.pdf (results/simrel/goal2/taq_xsec_exploratory/)
avoid these problems: their stock data are grey and black, and their families are labelled directly or through a shared
legend outside the axes. A corrected drivers figure would need a non-family colour for the points; none has been made.
