
def fmt_val(v):
    """Shortest exact rendering: 3 dp when exact there, 4 dp when the 4th is needed and
    exact (.8625 -- the paper quotes .950-.8625 = +.0875, so .863 would contradict it),
    otherwise round to 3 dp (.895833 -> .896, matching the text)."""
    if abs(v * 1000 - round(v * 1000)) < 1e-9:
        return f"{v:.3f}".lstrip("0")
    if abs(v * 10000 - round(v * 10000)) < 1e-9:
        return f"{v:.4f}".lstrip("0")
    return f"{v:.3f}".lstrip("0")

# -*- coding: utf-8 -*-
"""Fig 1 (teaser): the reading ladder shown ON geometry, paired with the measured result.

Panel (a): one centered rotation of the paper's L-shape; what each reading sees of it.
Panel (b): measured tie-aware accuracy of exactly those readings on both frozen tests.
Authored at the TRUE placed width (.97 * 7.0 in AAAI full width); no bbox_inches='tight'.
Palette tokens shared with Fig 2: TEAL #0E7C7B / ORANGE #D55E00 / truth gray #9AA1AA.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, Polygon
from matplotlib.path import Path

C_TEAL = "#0E7C7B"; C_ORANGE = "#D55E00"; C_TRUTH = "#9AA1AA"; C_ARR = "#CC3311"
INK = "#20242a"; SUB = "#586069"
C_ORANGE_T = "#B35000"  # text-only orange, WCAG contrast 5.2:1 on white

plt.rcParams.update({
    # Serif to match the AAAI body face (TeX Gyre Termes); reference papers at this venue
    # carry zero sans-serif glyphs inside figures. Also keeps every glyph out of Type 3.
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "pdf.fonttype": 42,
})

# ---- the same L-shape as Fig 2, centered on its filled-point centroid ----
L = np.array([[0, 0], [1.5, 0], [1.5, 0.45], [0.55, 0.45], [0.55, 1.15], [0, 1.15]])

def fillpts(poly, nx=26, ny=26):
    mn, mx = poly.min(0), poly.max(0)
    X, Y = np.meshgrid(np.linspace(mn[0], mx[0], nx), np.linspace(mn[1], mx[1], ny))
    P = np.column_stack([X.ravel(), Y.ravel()])
    return P[Path(poly).contains_points(P)]

O = fillpts(L)
c = O.mean(0)
L0, O0 = L - c, O - c                      # centered original
ang = np.deg2rad(24)
R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
L1, O1 = L0 @ R.T, O0 @ R.T               # centered rotation: centroid fixed by construction

def cov_ellipse(P, k=1.7):
    C = np.cov(P.T)
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    w, V = w[order], V[:, order]
    return 2 * k * np.sqrt(w), np.degrees(np.arctan2(V[1, 0], V[0, 0]))

# Panel (a) is aspect-locked, so it letterboxes inside the axes box; panel (b) filled the whole
# canvas height with a sparse .50-.86 band. Shortening the canvas costs (a) nothing and squeezes
# the empty band in (b).
fig = plt.figure(figsize=(6.79, 2.30))
grid = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0],
                        left=0.005, right=0.99, top=0.905, bottom=0.175, wspace=0.20)

# ================================ panel (a) ================================
ax = fig.add_subplot(grid[0, 0])
ax.set_axis_off(); ax.set_aspect("equal")
ax.set_xlim(-1.25, 6.9); ax.set_ylim(-2.02, 1.72)

STATION_DX = (0.0, 2.75, 5.5)
FAINT, BOLD = 0.20, 0.50

def draw_pair(dx, face_alpha, edge_alpha):
    ax.add_patch(Polygon(L0 + [dx, 0], closed=True, facecolor=C_TRUTH,
                         edgecolor="#6b7178", alpha=face_alpha, lw=0.7, zorder=2))
    ax.add_patch(Polygon(L1 + [dx, 0], closed=True, facecolor="none",
                         edgecolor=C_TEAL, alpha=edge_alpha + 0.25, lw=1.15, zorder=3))

def station_text(dx, name, verdict, v_teal, v_orange):
    ax.text(dx, -1.02, name, ha="center", va="top", fontsize=9, weight="bold", color=INK)
    ax.text(dx, -1.36, verdict, ha="center", va="top", fontsize=9, color=SUB)
    ax.text(dx - 0.07, -1.70, v_teal, ha="right", va="top", fontsize=9, color=C_TEAL)
    ax.text(dx, -1.70, "·", ha="center", va="top", fontsize=9, color=SUB)
    ax.text(dx + 0.07, -1.70, v_orange, ha="left", va="top", fontsize=9, color=C_ORANGE_T)

# -- station 1: centroid -- both readings are one identical point
dx = STATION_DX[0]
draw_pair(dx, FAINT, FAINT)
ax.plot([dx], [0], marker="o", ms=4.2, color="#6b7178", zorder=6)
ax.plot([dx], [0], marker="o", ms=8.5, mfc="none", mec=C_TEAL, mew=1.3, zorder=6)
ax.annotate("same point", xy=(dx + 0.11, -0.05), xytext=(dx + 0.85, -0.68),
            fontsize=9, color=SUB, style="italic",
            arrowprops=dict(arrowstyle="-", color=SUB, lw=0.6))
station_text(dx, "Centroid", "exact tie", ".500", ".500")

# -- station 2: covariance -- the ellipse tilts, but only slightly
dx = STATION_DX[1]
draw_pair(dx, FAINT, FAINT)
for P, color, ls in ((O0, "#6b7178", "-"), (O1, C_TEAL, (0, (4, 2)))):
    (w1, w2), theta = cov_ellipse(P)
    ax.add_patch(Ellipse((dx, 0), w1, w2, angle=theta, facecolor="none",
                         edgecolor=color, lw=1.25, ls=ls, zorder=5))
station_text(dx, "Covariance", "tilts: partial", ".8625", ".896")

# -- station 3: dense -- the full generic shape moves (points on the axis stay fixed)
dx = STATION_DX[2]
draw_pair(dx, BOLD, BOLD)
edge = np.array([[0.0, 0.0], [1.5, 0.0], [1.5, 0.45], [0.55, 0.85], [0.55, 1.15],
                 [0.0, 1.15], [0.75, 0.0], [0.0, 0.6]]) - c
for p0, p1 in zip(edge, edge @ R.T):
    if np.linalg.norm(p1 - p0) < 0.12:
        continue
    ax.annotate("", xy=p1 + [dx, 0], xytext=p0 + [dx, 0],
                arrowprops=dict(arrowstyle="-|>", color=C_ARR, lw=1.0, alpha=0.9,
                                shrinkA=0, shrinkB=0), zorder=6)
station_text(dx, "Dense shape", "shape moves", ".950", "1.000")

ax.set_title("(a)  One centered rotation, three readings", loc="left", fontsize=9,
             weight="bold", color=INK, pad=4, x=0.01)
ax.text(-1.22, 1.62, "gauge frozen; rotation about the centroid",
        fontsize=9, color=SUB, va="top")

# ================================ panel (b) ================================
ax = fig.add_subplot(grid[0, 1])
labels = ["Centroid", "Covar.", "Mom. 2–4", "Dense"]
x = np.arange(len(labels), dtype=float)
tless = np.array([0.500, 0.8625, np.nan, 0.950])
# full-precision from results_20260720_tyol_external_analysis.json; 0.9315 as a literal
# formats to .931 under float rounding and disagreed with Table 2's .932.
tyol = np.array([0.500, 0.895833, 0.931548, 1.000])
tless_ci = np.array([(0.5, 0.5), (0.8125, 0.9063), (np.nan, np.nan), (0.9188, 0.9781)])
tyol_ci = np.array([(0.5, 0.5), (0.8303, 0.9494), (0.8631, 0.9851), (1.0, 1.0)])
D = 0.13

ax.axhline(0.5, color=SUB, lw=0.8, ls="--", zorder=1)
ax.text(3.42, 0.492, "exact tie (predicted)", va="top", ha="right", color=SUB, fontsize=9)

# Marker SHAPE also separates the datasets: teal and orange have nearly the same gray level,
# and AAAI requires figures to be decipherable without color.
for vals, ci, color, dxx, name, mk in ((tless, tless_ci, C_TEAL, -D, "T-LESS", "o"),
                                       (tyol, tyol_ci, C_ORANGE, +D, "TYO-L", "s")):
    m = ~np.isnan(vals)
    tie = m & (vals == 0.5)
    meas = m & (vals != 0.5)
    ax.errorbar(x[meas] + dxx, vals[meas],
                yerr=[vals[meas] - ci[meas, 0], ci[meas, 1] - vals[meas]],
                fmt=mk, ms=4.6, color=color, elinewidth=1.0, capsize=2.2,
                capthick=1.0, zorder=5, label=name)
    ax.plot(x[tie] + dxx, vals[tie], mk, ms=4.6, mfc="white", mec=color,
            mew=1.3, zorder=5)
    for xi, vi, lo, hi in zip(x[meas], vals[meas], ci[meas, 0], ci[meas, 1]):
        if color == C_ORANGE and xi == x[-1]:
            # rightmost point: a left-aligned label ran past the figure edge and was
            # clipped ("1.000" -> "1.00"); centre it above the marker instead.
            ax.text(xi + dxx, vi + 0.022, fmt_val(vi),
                    ha="center", va="bottom", color=C_ORANGE_T, fontsize=9)
        elif color == C_ORANGE:
            ax.text(xi + dxx + 0.07, min(hi + 0.018, 1.045), fmt_val(vi),
                    ha="left", va="bottom", color=C_ORANGE_T, fontsize=9)
        else:
            ax.text(xi + dxx - 0.07, lo - 0.018, fmt_val(vi),
                    ha="right", va="top", color=color, fontsize=9)

ax.set_ylim(0.42, 1.07); ax.set_xlim(-0.5, 3.5)
ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax.set_ylabel("Tie-aware accuracy", fontsize=9, labelpad=2)
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.grid(axis="y", color="#e4e6e9", lw=0.6, zorder=0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color("#b8bcc2")
ax.tick_params(colors="#6b7178", labelcolor=INK)
# Left-middle is the only region with no marker, no CI whisker and no value label; the former
# lower-right placement collided with the "exact tie (predicted)" annotation.
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.02, 0.26),
          handletextpad=0.3, borderaxespad=0.0, fontsize=9, labelspacing=0.3)
ax.set_title("(b)  Measured accuracy", loc="left", fontsize=9, weight="bold",
             color=INK, pad=4)
ax.text(0.98, 0.40, "95% scene-cluster\nbootstrap CIs", transform=ax.transAxes,
        ha="right", va="center", fontsize=9, color=SUB, linespacing=1.1)

# ---- guard: every label lies fully inside the canvas and no two labels overlap ----
fig.canvas.draw(); _r = fig.canvas.get_renderer(); _fb = fig.bbox
_T = [t for a in fig.axes for t in a.texts if t.get_text().strip()] +      [t for a in fig.axes if a.axison for t in a.get_xticklabels() + a.get_yticklabels() if t.get_text() and t.get_visible()] +      [a.title for a in fig.axes if a.get_title(loc="left")] + list(fig.texts)
_B = [(t.get_text(), t.get_window_extent(_r)) for t in _T]
for n, b in _B:
    assert b.x0 >= _fb.x0 and b.x1 <= _fb.x1 and b.y0 >= _fb.y0 and b.y1 <= _fb.y1,         f"label {n!r} is clipped by the figure edge"
for i, (n1, b1) in enumerate(_B):
    for n2, b2 in _B[i + 1:]:
        if n1 != "·" and n2 != "·":
            assert not b1.overlaps(b2), f"label {n1!r} overlaps {n2!r}"
print("label guard: OK")

fig.savefig("figs/fig_moment_hierarchy.pdf")
fig.savefig("figs/fig_moment_hierarchy.png", dpi=240)
print("saved", fig.get_size_inches())
