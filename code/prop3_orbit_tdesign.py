"""Orbit form of Proposition 3: for every k there is one rigid body X and a rotation R outside
Stab(X) such that R#X and X share all central moments through order k, yet differ as shapes.

Construction: a positive-weight spherical t-design (t >= k) from a Gauss-Legendre x uniform-azimuth
product rule. Its moments through order t equal those of the uniform sphere measure, which are
rotation invariant, so every rotation preserves them; the point set has a finite rotation stabilizer,
so a generic rotation moves it. Dense (Chamfer) residual separates the two.
"""
import itertools, json
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def product_design(t):
    nz = t // 2 + 1                      # Gauss-Legendre exact to degree 2nz-1 >= t
    nphi = t + 1                         # trig exact to degree t
    z, wz = np.polynomial.legendre.leggauss(nz)
    phi = 2 * np.pi * (np.arange(nphi) + 0.5) / nphi
    pts, w = [], []
    for zi, wi in zip(z, wz):
        r = np.sqrt(1 - zi ** 2)
        for p in phi:
            pts.append([r * np.cos(p), r * np.sin(p), zi]); w.append(wi / nphi)
    w = np.array(w)
    return np.array(pts), w / w.sum()


def central_moments(x, w, k):
    m = w @ x
    y = x - m
    out = {}
    for order in range(2, k + 1):
        for idx in itertools.combinations_with_replacement(range(3), order):
            out[idx] = float(w @ np.prod(y[:, idx], axis=1))
    return m, out


def chamfer(a, b):
    return float(cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean()) / 2


def stabilizer_size(x, tol=1e-9):
    # rotations mapping the set to itself are determined by images of two non-parallel points;
    # brute-force over candidate images (small sets only)
    i, j = 0, next(j for j in range(1, len(x)) if np.linalg.norm(np.cross(x[0], x[j])) > 1e-3)
    tree, count = cKDTree(x), 0
    for a in range(len(x)):
        for b in range(len(x)):
            if abs(x[a] @ x[b] - x[i] @ x[j]) > 1e-9 or a == b:
                continue
            src = np.stack([x[i], x[j], np.cross(x[i], x[j])])
            dst = np.stack([x[a], x[b], np.cross(x[a], x[b])])
            R = np.linalg.solve(src, dst).T
            if np.allclose(R.T @ R, np.eye(3), atol=1e-8) and np.linalg.det(R) > 0:
                if tree.query(x @ R.T)[0].max() < 1e-7:
                    count += 1
    return count


rng = np.random.default_rng(20261025)
report = []
for k in (3, 5, 8, 12):
    x, w = product_design(k)
    m0, mom0 = central_moments(x, w, k)
    worst, rows = 0.0, []
    for _ in range(20):
        R = Rotation.random(random_state=rng).as_matrix()
        xr = x @ R.T
        m1, mom1 = central_moments(xr, w, k)
        worst = max(worst, max(abs(mom0[key] - mom1[key]) for key in mom0), float(np.abs(m0 - m1).max()))
        rows.append(chamfer(x, xr))
    # also order k+1 is NOT always preserved for this body (shows the bound is tight-ish)
    _, a = central_moments(x, w, k + 4)
    _, b = central_moments(x @ Rotation.random(random_state=rng).as_matrix().T, w, k + 4)
    higher = max(abs(a[key] - b[key]) for key in a)
    C = (w[:, None] * (x - w @ x)).T @ (x - w @ x)
    rec = {"k": k, "points": len(x), "stabilizer_order": stabilizer_size(x),
           "max_moment_diff_through_k": worst, "min_chamfer_over_20_rotations": min(rows),
           "max_moment_diff_through_k_plus_4": higher,
           "covariance_eigenvalues": np.linalg.eigvalsh(C).round(12).tolist()}
    report.append(rec); print(json.dumps(rec))
json.dump(report, open(__file__.replace(".py", "_results.json"), "w"), indent=2)
