import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({
    # Serif to match the AAAI body face; see fig_moment_hierarchy.py.
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.3,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 7.6,
    "axes.linewidth": 0.75,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

teal = "#148A8A"
orange = "#D76B27"
navy = "#2D4F73"
gray = "#8A9299"
light = "#D7DCE0"

# Authored at the TRUE placed width (.86 * 7.0 in AAAI full width); no bbox_inches='tight',
# so the authored font sizes are the final printed sizes (previously scaled to 0.857).
fig, axes = plt.subplots(1, 2, figsize=(6.02, 1.89), gridspec_kw={"wspace": 0.34})

# Frozen fine-yaw sweep: pairwise probability that the dense score ranks
# the intended action above a yaw-perturbed candidate.
degrees = np.array([3, 5, 8, 11, 15, 20])
dense = np.array([0.6770833, 0.7734375, 0.8854167, 0.9401042, 0.9739583, 0.9895833])
ax = axes[0]
ax.plot(degrees, dense, color=teal, marker="o", lw=2.0, ms=4.4, label="Dense certificate")
ax.axhline(0.5, color=gray, lw=1.4, ls="--", label="Centroid (exact tie)")
ax.axhline(0.75, color=light, lw=0.9, ls=":")
# Above the curve: the lower-right quadrant is reserved for the legend panel.
ax.annotate("0.77 at 5 deg", (5, dense[1]), xytext=(3.1, 0.90),
            arrowprops={"arrowstyle": "-", "color": teal, "lw": 0.8}, color=teal)
ax.annotate("0.94 at 11 deg", (11, dense[3]), xytext=(12.2, 0.86),
            arrowprops={"arrowstyle": "-", "color": teal, "lw": 0.8}, color=teal)
ax.set(xlabel="Yaw perturbation (degrees)", ylabel="Pairwise ranking accuracy",
       title="(a) Fine-resolution ranking (n=384)")
ax.set_xticks(degrees)
ax.set_ylim(0.45, 1.02)
ax.grid(axis="y", color="#E7E9EB", lw=0.7)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
# Opaque white panel so the y-gridlines do not run through the legend text.
leg = ax.legend(loc="lower right", bbox_to_anchor=(1.005, 0.13), frameon=True,
                facecolor="white", edgecolor="none", framealpha=1.0,
                borderpad=0.45, labelspacing=0.35, handletextpad=0.5)
leg.set_zorder(5)

# Frozen paired-seed behavioral-cloning selection study.
labels = ["Dense", "Centroid", "Use\nall", "Random", "Clean\nonly"]
means = np.array([0.6333333, 0.3229167, 0.3208333, 0.28125, 0.5979167])
stds = np.array([0.1317616, 0.1347419, 0.1418504, 0.1409141, 0.1761741])
colors = [teal, orange, gray, gray, navy]
ax = axes[1]
x = np.arange(len(labels))
ax.bar(x, means, yerr=stds, capsize=2.7, width=0.69, color=colors,
       edgecolor="white", linewidth=0.5, error_kw={"lw": 0.9, "ecolor": "#4A4A4A"})
for i, value in enumerate(means):
    ax.text(i, value + stds[i] + 0.02, f"{value:.3f}", ha="center", va="bottom", fontsize=7.6)
# Paired-increment callout: bracket spans the two arms compared, text sits clear of both the
# bar labels below it and the y-axis tick labels to its left ("paired" is stated in the caption).
ax.plot([0, 1], [0.90, 0.90], color=teal, lw=0.9)
ax.plot([0, 0], [0.87, 0.90], color=teal, lw=0.9)
ax.plot([1, 1], [0.87, 0.90], color=teal, lw=0.9)
ax.text(0.85, 0.93, r"$\Delta$=+.310 [+.219,+.392]", ha="center", va="bottom",
        color=teal, fontsize=7.5)
ax.set(xlabel="Demonstration-selection rule", ylabel="Held-out success rate",
       title="(b) Downstream BC (16 paired seeds)")
ax.set_xticks(x, labels)
ax.set_ylim(0, 1.05)
ax.grid(axis="y", color="#E7E9EB", lw=0.7)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)

fig.subplots_adjust(left=0.088, right=0.995, top=0.88, bottom=0.28)
fig.savefig("figs/fig_placeyaw_boundary.pdf")
fig.savefig("figs/fig_placeyaw_boundary.png", dpi=240)
