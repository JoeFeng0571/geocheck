# -*- coding: utf-8 -*-
r"""Teaser (core mechanism) -- v3, drawn AT TRUE PRINT SIZE.

Two defects fixed relative to v1:

 (1) SCALE.  v1 was authored at figsize 7.4in wide and then placed at \linewidth
     in a 3.3in AAAI column, i.e. every glyph was shrunk to ~44% of its nominal
     size: the 8.5pt in-figure text printed at ~3.8pt and the 10.8pt title at
     ~4.8pt, well under the ~6pt floor. That -- not any "hand-drawn" styling --
     is why the figure read as blurry/amateur. v3 is authored at 3.32in, the
     actual column width, so a 7pt label prints as 7pt.

 (2) ENCODING.  v1 drew per-point error arrows only in the RIGHT panel, so the
     left panel never showed the residual it claims is 1.0x -- the absence read
     as "arrows forgotten", not "error absorbed". v3 draws the SAME arrows and
     the SAME residual bar in both panels; only their LENGTH differs. That is
     the paper's claim, made visible.

Real 2D rigid transforms + real Chamfer residual ratios (computed, printed).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch
from matplotlib.path import Path
import matplotlib.lines as mlines

C_TRUTH = "#9AA1AA"; C_OPT = "#D55E00"; C_HELD = "#0E7C7B"; C_ARR = "#CC3311"
INK = "#20242a"; SUB = "#586069"
C_OPT_T = "#B35000"  # text-only orange, WCAG contrast 5.2:1 on white
rng = np.random.default_rng(3)

L = np.array([[0, 0], [1.5, 0], [1.5, 0.45], [0.55, 0.45], [0.55, 1.15], [0, 1.15]])
def fillpts(poly, nx=24, ny=24):
    mn, mx = poly.min(0), poly.max(0)
    X, Y = np.meshgrid(np.linspace(mn[0], mx[0], nx), np.linspace(mn[1], mx[1], ny))
    P = np.column_stack([X.ravel(), Y.ravel()])
    return P[Path(poly).contains_points(P)]
O = fillpts(L)

def rigid(deg, tx, ty):
    a = np.deg2rad(deg); c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]]), np.array([tx, ty])
def app(Rt, P): R, t = Rt; return P @ R.T + t

T = rigid(16, 1.0, 0.6); cen = app(T, O).mean(0)
truth  = app(T, O) + rng.normal(0, 0.006, O.shape)
truthL = app(T, L)
def err_about(P, deg, dx, dy, c):
    R, _ = rigid(deg, 0, 0); return (P - c) @ R.T + c + np.array([dx, dy])
Ohat  = err_about(app(T, O), 9, 0.323, 0.182, cen)
OhatL = err_about(truthL,     9, 0.323, 0.182, cen)
Ocorr = app(T, O)

def procrustes(src, dst):
    ms, md = src.mean(0), dst.mean(0); H = (src - ms).T @ (dst - md) / len(src)
    U, _, Vt = np.linalg.svd(H); d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, d]) @ U.T; return R, md - R @ ms
def chamfer(a, b):
    return np.linalg.norm(a[:, None] - b[None], axis=2).min(1).mean()

Rw, tw = procrustes(Ohat, truth);  optw = Ohat @ Rw.T + tw; optwL = OhatL @ Rw.T + tw
Rc, tc = procrustes(Ocorr, truth); optc = Ocorr @ Rc.T + tc
ratio_opt = chamfer(optw, truth) / chamfer(optc, truth)
idx = rng.permutation(len(O)); held = idx[: len(O) // 2]
ratio_held = chamfer(Ohat[held], truth) / chamfer(Ocorr[held], truth)
print(f"opt ratio={ratio_opt:.2f}x   held ratio={ratio_held:.2f}x")

# ---- authored at the TRUE placed width (AAAI single column = 3.32 in) ----
COLW = 3.30
import os
YTOP = float(os.environ.get("YTOP", 0.40)); RFX = float(os.environ.get("RFX", -0.50)); RFY = float(os.environ.get("RFY", 0.75))
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "ps.fonttype": 42})
# Title row and key row moved into the LaTeX caption; the panels keep the whole canvas.
fig, (axL, axR) = plt.subplots(1, 2, figsize=(COLW, 1.52))
fig.subplots_adjust(left=0.015, right=0.985, top=0.775, bottom=0.02, wspace=0.05)

allp = np.vstack([truthL, OhatL, optwL])
xlo, xhi = allp[:, 0].min() - 0.22, allp[:, 0].max() + 0.22
ylo, yhi = allp[:, 1].min() - 0.60, allp[:, 1].max() + YTOP
def style(ax):
    ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("#fcfcfd")
    for sp in ax.spines.values():
        sp.set_edgecolor("#dcdfe3"); sp.set_linewidth(0.6)
def pfill(ax, P, fc, ec, alpha, lw=1.3, z=3, ls="-"):
    ax.add_patch(Polygon(P, closed=True, fc=fc, ec=ec, alpha=alpha, lw=lw, zorder=z, ls=ls,
                         joinstyle="round"))

def err_arrows(ax, src, dst):
    """Identical encoding in BOTH panels: red per-point error, candidate -> truth."""
    for k in range(len(src)):
        if np.linalg.norm(dst[k] - src[k]) < 0.035:   # absorbed -> a dot, not a stub arrow
            ax.plot([dst[k][0]], [dst[k][1]], marker="o", ms=2.2, mfc=C_ARR, mec="none",
                    zorder=8, alpha=0.95)
        else:
            ax.annotate("", xy=dst[k], xytext=src[k],
                        arrowprops=dict(arrowstyle="-|>", color=C_ARR, lw=1.25, alpha=0.95,
                                        mutation_scale=7), zorder=8)

# residual magnitude bar: identical scale in both panels; only the LENGTH differs
BAR_Y = ylo + 0.13; BAR_X0 = xlo + 0.16; BAR_FULL = (xhi - xlo) - 0.32
def resbar(ax, ratio, color):
    w = BAR_FULL * (ratio / ratio_held)
    for width, fc, z in ((BAR_FULL, "#eceef0", 6), (max(w, 0.07), color, 7)):
        ax.add_patch(FancyBboxPatch((BAR_X0, BAR_Y - 0.075), width, 0.15,
                                    boxstyle="round,pad=0,rounding_size=0.075",
                                    fc=fc, ec="none", alpha=1.0 if z == 6 else 0.93, zorder=z))

# ---------------- LEFT: OPTIMIZED (free re-fit) ----------------
style(axL)
pfill(axL, truthL, C_TRUTH, "#6b7178", 0.45, 1.3, 3)
pfill(axL, OhatL, "none", C_OPT, 0.55, 1.0, 4, ls=(0, (3, 1.6)))
pfill(axL, optwL, C_OPT, C_OPT, 0.30, 1.4, 5)
g, t = OhatL.mean(0), optwL.mean(0)
axL.annotate("", xy=(t[0], t[1] + 0.05), xytext=(g[0], g[1] + 0.05),
             arrowprops=dict(arrowstyle="-|>", color=C_OPT, lw=1.1, alpha=0.9,
                             connectionstyle="arc3,rad=0.32", mutation_scale=8), zorder=6)
axL.text(t[0] + RFX, t[1] + RFY, "re-fit", fontsize=9, style="italic", color=C_OPT_T,
         ha="center", va="bottom", zorder=9)
pfill(axL, truthL, "none", "#6b7178", 0.95, 1.3, 7)
err_arrows(axL, optwL, truthL)
resbar(axL, ratio_opt, C_OPT)

# ---------------- RIGHT: HELD-OUT (no re-fit) ----------------
style(axR)
pfill(axR, truthL, C_TRUTH, "#6b7178", 0.45, 1.3, 3)
pfill(axR, OhatL, C_HELD, C_HELD, 0.38, 1.4, 5)
pfill(axR, truthL, "none", "#6b7178", 0.95, 1.3, 7)
err_arrows(axR, OhatL, truthL)
resbar(axR, ratio_held, C_HELD)

# badges: the number only -- no in-figure prose
HALO = dict(fc="white", ec="none", alpha=0.78, pad=1.0)
axL.text(0.965, 0.985, f"{ratio_opt:.1f}$\\times$", transform=axL.transAxes, ha="right", va="top",
         fontsize=16.5, fontweight="bold", color=C_OPT_T, zorder=10, bbox=HALO)
# one decimal, exactly as computed on the geometry drawn here (12.1x). Do NOT round
# this to the paper's 12.4x: that number comes from the measured 3D sweep, not from
# this 2D illustration, and forcing them to agree would falsify the figure's own value.
axR.text(0.965, 0.985, f"{ratio_held:.1f}$\\times$", transform=axR.transAxes, ha="right", va="top",
         fontsize=16.5, fontweight="bold", color=C_HELD, zorder=10, bbox=HALO)
for ax in (axL, axR):                      # label ABOVE the bar, never on it
    # va="baseline" + explicit gap: descenders (g) must clear the bar top
    # (BAR_Y + 0.075); the gap is checked numerically below.
    ax.text((xlo + xhi) / 2, BAR_Y + 0.075 + 0.13, "wrong-action residual", ha="center",
            va="baseline", fontsize=9, color=SUB, zorder=9)

fig.text(0.265, 0.925, "Optimized: free re-fit", ha="center", fontsize=9,
         fontweight="bold", color=C_OPT_T)
fig.text(0.265, 0.825, "error absorbed", ha="center", fontsize=9, color=SUB)
fig.text(0.735, 0.925, "Held-out: no re-fit", ha="center", fontsize=9,
         fontweight="bold", color=C_HELD)
fig.text(0.735, 0.825, "error exposed", ha="center", fontsize=9, color=SUB)

# ---- overlap guard: every text bbox must be disjoint from bars / other texts ----
fig.canvas.draw(); _r = fig.canvas.get_renderer()
_texts = [t for ax in (axL, axR) for t in ax.texts] + list(fig.texts)
_boxes = [(t.get_text(), t.get_window_extent(_r)) for t in _texts if t.get_text()]
_bars = [p.get_window_extent(_r) for ax in (axL, axR) for p in ax.patches
         if isinstance(p, FancyBboxPatch)]
for name, bb in _boxes:
    for pb in _bars:
        assert not bb.overlaps(pb), f"text {name!r} overlaps residual bar"
for i, (n1, b1) in enumerate(_boxes):
    for n2, b2 in _boxes[i + 1:]:
        assert not b1.overlaps(b2), f"text {n1!r} overlaps {n2!r}"
# text must not sit on any drawn outline (sampled densely along every polygon edge)
def _edge_px(ax, P):
    Q = np.vstack([P, P[:1]]); pts = []
    for a, b in zip(Q[:-1], Q[1:]):
        for u in np.linspace(0, 1, 60): pts.append(a + u * (b - a))
    return ax.transData.transform(np.array(pts))
_outl = [(axL, truthL), (axL, OhatL), (axL, optwL), (axR, truthL), (axR, OhatL)]
for ax in (axL, axR):
    for t in ax.texts:
        if not t.get_text(): continue
        bb = t.get_window_extent(_r)
        if t.get_bbox_patch() is not None: bb = t.get_bbox_patch().get_window_extent(_r)
        for a2, P in _outl:
            if a2 is not ax: continue
            E = _edge_px(ax, P)
            hit = ((E[:, 0] > bb.x0 - 2) & (E[:, 0] < bb.x1 + 2) & (E[:, 1] > bb.y0 - 2) & (E[:, 1] < bb.y1 + 2)).sum()
            assert hit == 0, f"text {t.get_text()!r} touches a shape outline ({hit} px samples)"
print("overlap guard: OK")

out = __file__.rsplit(".", 1)[0]
fig.savefig(out + ".pdf")
fig.savefig(out + ".png", dpi=400)
print("saved at true column width %.2f in" % COLW)
