"""Supplement figure: PlaceAtYaw positive regime (a) and downstream BC value (b).

Authored at the TRUE placed width (full AAAI text width, 7.0 in; included at \textwidth),
no bbox_inches='tight', so every printed label is >= 9 pt. Labels are placed directly on
the data (no legend box) and a guard at the end asserts that no label touches another
label, a plotted line, a bar, or the canvas edge.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.linewidth": 0.75, "pdf.fonttype": 42, "ps.fonttype": 42,
})

teal = "#148A8A"; teal_t = "#0E7375"      # text teal: >= 4.5:1 on white
orange = "#D76B27"; navy = "#2D4F73"; gray = "#8A9299"; gray_t = "#5C636A"; light = "#D7DCE0"

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.25), gridspec_kw={"wspace": 0.30})

# (a) Frozen fine-yaw sweep: P(dense score ranks the intended action above a yaw-perturbed one).
degrees = np.array([3, 5, 8, 11, 15, 20])
dense = np.array([0.6770833, 0.7734375, 0.8854167, 0.9401042, 0.9739583, 0.9895833])
ax = axes[0]
ax.plot(degrees, dense, color=teal, marker="o", lw=2.0, ms=4.4)
ax.axhline(0.5, color=gray, lw=1.4, ls="--")
ax.axhline(0.75, color=light, lw=0.9, ls=":")
# direct labels, all in the empty region BELOW the curve
ax.annotate("0.77 at 5 deg", (5, dense[1]), xytext=(6.3, 0.70), va="center",
            arrowprops={"arrowstyle": "-", "color": teal, "lw": 0.8,
                        "shrinkA": 1, "shrinkB": 3}, color=teal_t)
ax.annotate("0.94 at 11 deg", (11, dense[3]), xytext=(12.0, 0.84), va="center",
            arrowprops={"arrowstyle": "-", "color": teal, "lw": 0.8,
                        "shrinkA": 1, "shrinkB": 3}, color=teal_t)
ax.text(20.3, 0.515, "centroid: exact tie", ha="right", va="bottom", color=gray_t)
ax.text(2.6, 0.635, "dense certificate", ha="left", va="top", color=teal_t)
ax.set(xlabel="Yaw perturbation (degrees)", ylabel="Pairwise ranking acc.",
       title="(a) Fine-resolution ranking (n=384)")
ax.set_xticks(degrees); ax.set_xlim(2, 21)
ax.set_ylim(0.45, 1.03); ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax.grid(axis="y", color="#E7E9EB", lw=0.7); ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)

# (b) Frozen paired-seed behavioral-cloning selection study.
labels = ["Dense", "Centroid", "Use\nall", "Random", "Clean\nonly"]
means = np.array([0.6333333, 0.3229167, 0.3208333, 0.28125, 0.5979167])
stds = np.array([0.1317616, 0.1347419, 0.1418504, 0.1409141, 0.1761741])
colors = [teal, orange, gray, gray, navy]
ax = axes[1]
x = np.arange(len(labels))
ax.bar(x, means, yerr=stds, capsize=2.7, width=0.66, color=colors,
       edgecolor="white", linewidth=0.5, error_kw={"lw": 0.9, "ecolor": "#4A4A4A"})
for i, value in enumerate(means):
    ax.text(i, value + stds[i] + 0.025, f"{value:.3f}", ha="center", va="bottom")
# paired-increment bracket sits ABOVE the tallest value label of the two arms it spans
BR = 1.00
ax.plot([0, 1], [BR, BR], color=teal, lw=0.9)
ax.plot([0, 0], [BR - 0.04, BR], color=teal, lw=0.9)
ax.plot([1, 1], [BR - 0.04, BR], color=teal, lw=0.9)
ax.text(0.5, BR + 0.025, r"$\Delta$=+.310 [+.219,+.392]", ha="left", va="bottom", color=teal_t)
ax.set(xlabel="Demonstration-selection rule", ylabel="Held-out success rate",
       title="(b) Downstream BC (16 paired seeds)")
ax.set_xticks(x, labels)
ax.set_ylim(0, 1.17); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.grid(axis="y", color="#E7E9EB", lw=0.7); ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)

fig.subplots_adjust(left=0.075, right=0.995, top=0.89, bottom=0.255)

# ---- guard: labels vs labels, data lines, bars, canvas edge ----
fig.canvas.draw(); r = fig.canvas.get_renderer(); FB = fig.bbox
def labels_of(a):
    out = [t for t in a.texts if t.get_text().strip()]
    out += [t for t in a.get_xticklabels() + a.get_yticklabels() if t.get_text()]
    out += [a.title, a.xaxis.label, a.yaxis.label]
    return [t for t in out if t.get_text()]
B = [(t.get_text(), t.get_window_extent(r), a) for a in axes for t in labels_of(a)]
for n, b, _ in B:
    assert FB.x0 <= b.x0 and b.x1 <= FB.x1 and FB.y0 <= b.y0 and b.y1 <= FB.y1, f"{n!r} clipped"
for i, (n1, b1, _) in enumerate(B):
    for n2, b2, _ in B[i + 1:]:
        assert not b1.overlaps(b2), f"{n1!r} overlaps {n2!r}"
for a in axes:
    gridlines = set(a.get_xgridlines() + a.get_ygridlines())
    segs = []
    for ln in a.get_lines():
        if ln in gridlines or ln.get_linestyle() == ":":
            continue
        P = ln.get_transform().transform(np.column_stack(ln.get_data()))
        if ln.get_linestyle() in ("None", "none", ""):       # error-bar caps: points only
            segs.extend(P); continue
        for p, q in zip(P[:-1], P[1:]):
            segs.extend(p + u * (q - p) for u in np.linspace(0, 1, 120))
    for c in a.collections:                                # error-bar stems
        for path in c.get_paths():
            P = c.get_transform().transform(path.vertices)
            for p, q in zip(P[:-1], P[1:]):
                segs.extend(p + u * (q - p) for u in np.linspace(0, 1, 120))
    S = np.array(segs)
    bars = [p.get_window_extent(r) for p in a.patches if isinstance(p, Rectangle)]
    for t in a.texts:
        if not t.get_text().strip():
            continue
        b = t.get_window_extent(r)
        inside = ((S[:, 0] > b.x0 - 1.5) & (S[:, 0] < b.x1 + 1.5) &
                  (S[:, 1] > b.y0 - 1.5) & (S[:, 1] < b.y1 + 1.5)).sum()
        assert inside == 0, f"{t.get_text()!r} touches a plotted line"
        for pb in bars:
            assert not b.overlaps(pb), f"{t.get_text()!r} overlaps a bar"
print("label guard: OK")

fig.savefig("figs/fig_placeyaw_boundary.pdf")
fig.savefig("figs/fig_placeyaw_boundary.png", dpi=240)
