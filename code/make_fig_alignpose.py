#!/usr/bin/env python3
"""
Figure 3: the AlignPose ladder. Single column (239 pt) at true print size -- no LaTeX rescaling,
so 7 pt labels stay 7 pt on the page.

Axis choice: the data occupy [.85, 1.0] but the meaningful floor is chance (.5), and cropping to
the data would render a partial -.143 loss as a cliff. A broken axis keeps the chance reference
visible while giving the data room -- the break is marked, so nothing is hidden.

Other decisions a reviewer checks:
  * the "released" rule at i=30 shows the shipped configuration already sits at the damaged point;
    the flat tail to 300 proves saturation, pre-empting "they cranked it until something moved".
  * error bars at i=30 carry the object-cluster bootstrap CI (7 clusters) -- the figure must not
    read as more precise than the design is.
  * inline labels instead of a legend box; weight and dash pattern (not hue alone) separate the
    series so the panel survives greyscale printing.
"""
import json
import matplotlib
matplotlib.use("Agg")
# MUST precede any figure creation: matplotlib defaults to Type 3, which AAAI rejects.
# 42 = TrueType, and it also folds the DejaVu fallback (pulled in by the degree sign and the
# minus glyph) into the same embeddable type. Verify with: pdffonts figs/fig_alignpose_ladder.pdf
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt

ORANGE, TEAL, AMBER, GREY = "#D55E00", "#0E7C7B", "#E69F00", "#9A9A9A"
# text-only shades with WCAG contrast > 4.5:1 on white (AAAI colour rule); lines keep the hues above
TEXT = {ORANGE: "#B35000", TEAL: TEAL, AMBER: "#946200", GREY: "#6E6E6E"}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.linewidth": 0.55, "xtick.major.width": 0.55, "ytick.major.width": 0.55,
})

A = json.load(open("results_alignpose_ap_full_analysis.json"))["results"]["frozen_1e-6"]
ITERS = [0, 5, 30, 120, 300]
X = list(range(len(ITERS)))

#            key        label     colour  lw    dash          label dy
SERIES = [("tra_0.5", "0.5 cm",   ORANGE, 1.55, (None, None),  0.000),
          ("rot_5.0", "5°",       TEAL,   1.25, (None, None), -0.010),
          ("tra_2.0", "2 cm",     AMBER,  1.00, (3.2, 1.5),    0.003),
          ("tra_4.0", "4 cm",     GREY,   0.95, (1.1, 1.4),    0.016)]

fig, (ax, axc) = plt.subplots(
    2, 1, figsize=(3.30, 1.98), sharex=True,
    gridspec_kw=dict(height_ratios=[7.4, 1.0], hspace=0.10))
fig.subplots_adjust(left=0.165, right=0.815, bottom=0.185, top=0.925)

# ---------------- main panel: the data ----------------
for key, lab, col, lw, dash, dy in SERIES:
    y = [A[key]["ladder"][f"i{i}"] for i in ITERS]
    ln, = ax.plot(X, y, color=col, lw=lw, zorder=3, solid_capstyle="round")
    if dash[0]:
        ln.set_dashes(dash)
    ax.plot(X[0], y[0], "o", color=col, ms=2.6, zorder=4)
    ax.text(4.13, y[-1] + dy, lab, color=TEXT[col], fontsize=9, va="center", ha="left")

for key, col in (("tra_0.5", ORANGE), ("rot_5.0", TEAL)):
    lo, hi = A[key]["post_ci"]
    m = A[key]["ladder"]["i30"]
    ax.errorbar([2], [m], yerr=[[m - lo], [hi - m]], fmt="o", color=col, ms=3.1,
                elinewidth=0.95, capsize=1.9, capthick=0.85, zorder=5)

ax.axvline(2, color="0.35", lw=0.6, ls=(0, (2.5, 1.6)), zorder=1)
ax.text(2.0, 1.017, "released", fontsize=9, ha="center", va="bottom", color="0.2")
ax.annotate("−.143", xy=(2.0, 0.857), xytext=(1.10, 0.815), fontsize=9, color=TEXT[ORANGE],
            ha="center", arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.8,
                                         shrinkA=2, shrinkB=3.5))
ax.set_ylim(0.775, 1.015)
ax.set_yticks([0.8, 0.9, 1.0])
ax.spines[["top", "right", "bottom"]].set_visible(False)
ax.tick_params(axis="x", length=0)
ax.tick_params(axis="y", length=2.0, pad=1.5)

# ---------------- chance strip ----------------
axc.axhline(0.5, color=GREY, lw=0.6, ls=":", zorder=0)
axc.axvline(2, color="0.35", lw=0.6, ls=(0, (2.5, 1.6)), zorder=1)
axc.text(4.13, 0.5, "chance", color=TEXT[GREY], fontsize=9, va="center", ha="left")
axc.set_ylim(0.485, 0.515)
axc.set_yticks([0.5])
axc.spines[["top", "right"]].set_visible(False)
axc.tick_params(axis="y", length=2.0, pad=1.5)
axc.tick_params(axis="x", length=2.0, pad=1.5)
axc.set_xticks(X); axc.set_xticklabels([str(i) for i in ITERS])
axc.set_xlim(-0.13, 4.08)
axc.set_xlabel("refinement iterations", labelpad=1.5)

# ---------------- explicit break marks ----------------
kw = dict(marker=[(-1, -0.55), (1, 0.55)], markersize=3.6, linestyle="none",
          color="k", mec="k", mew=0.7, clip_on=False)
ax.plot([0], [0], transform=ax.transAxes, **kw)
axc.plot([0], [1], transform=axc.transAxes, **kw)

fig.text(0.010, 0.59, "ranking accuracy", rotation=90, va="center", fontsize=9)

fig.savefig("figs/fig_alignpose_ladder.pdf")     # no bbox_inches: true size preserved
fig.savefig("_alignpose_ladder_preview.png", dpi=300)
print("size:", fig.get_size_inches()[0] * 72, "pt wide x", fig.get_size_inches()[1] * 72, "pt")
