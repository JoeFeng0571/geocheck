"""Approximate-orbit robustness: from an exact collapse theorem to a quantitative bound.

The exact statement says a profiled score is *constant* on a nuisance prediction orbit.
Real objects rarely have an exact stabilizer, and real solvers do not return the global
infimum, so the exact statement alone cannot be applied to measured data. This module
supplies the quantitative version and the machinery to check it numerically.

Setting. For candidate ``T`` the nuisance prediction orbit is

    Psi(T) = { N T . O : N in nuisance family },

and the reported score is the profiled loss

    s(T; Y) = inf_{p in Psi(T)} ell(p, Y).

Proposition (orbit-proximity bound). If ``ell(., Y)`` is ``L``-Lipschitz in its first
argument with respect to the metric used for the Hausdorff distance, then

    | s(T1; Y) - s(T2; Y) |  <=  L * d_H( Psi(T1), Psi(T2) ).

Proof. For any ``a in Psi(T1)`` there is ``b in Psi(T2)`` with ``d(a,b) <= d_H``, so
``ell(b) <= ell(a) + L d_H`` and therefore ``inf_{Psi(T2)} ell <= inf_{Psi(T1)} ell +
L d_H``. Exchanging the roles of ``T1`` and ``T2`` gives the absolute value. Exact
orbit coincidence (``d_H = 0``) recovers the exact theorem as the special case.

Proposition (with an inexact solver). If a numerical routine returns ``s_hat_i`` with a
one-sided global suboptimality certificate ``s_i <= s_hat_i <= s_i + eps_i``, then

    | s_hat_1 - s_hat_2 |  <=  L * d_H( Psi(T1), Psi(T2) ) + max(eps_1, eps_2).

Proof. ``s_hat_1 - s_hat_2 <= (s_1 + eps_1) - s_2 <= |s_1 - s_2| + eps_1``, and
symmetrically, so the difference is at most ``|s_1 - s_2| + max(eps_1, eps_2)``; apply
the previous proposition.

Scope, stated because it limits what may be claimed. The bound needs a compact orbit
(so the Hausdorff distance is finite), a Lipschitz loss on the region actually visited,
and -- for the second form -- a suboptimality certificate that a local optimizer does
*not* provide. Without such a certificate the bound explains an observation; it is not a
deployment guarantee. The bound is also one-sided in usefulness: small ``d_H`` forces
scores together (candidates become indistinguishable), while large ``d_H`` permits but
does not guarantee separation.
"""

import numpy as np

__all__ = ["orbit_points", "hausdorff", "score_gap_bound", "profiled_score"]

_EPS = 1e-12


def orbit_points(T, nuisances, obj):
    """Sample the prediction orbit ``{N T . O}`` for a list of nuisance transforms.

    ``T`` and each entry of ``nuisances`` are ``(k+1, k+1)`` homogeneous matrices; ``obj``
    is an ``(n, k)`` array of object points. Returns an ``(len(nuisances), n, k)`` array.
    """
    T = np.asarray(T, float)
    obj = np.asarray(obj, float)
    k = obj.shape[1]
    homo = np.column_stack([obj, np.ones(len(obj))])
    out = []
    for N in nuisances:
        M = np.asarray(N, float) @ T
        out.append((homo @ M.T)[:, :k])
    return np.asarray(out)


def hausdorff(A, B):
    """Hausdorff distance between two finite sets of predictions.

    Each of ``A``, ``B`` is ``(m, n, k)``: a set of ``m`` predicted point clouds. The
    metric between two predictions is the root-mean-square point displacement, which is
    the metric under which a least-squares residual is Lipschitz.
    """
    A, B = np.asarray(A, float), np.asarray(B, float)
    d = np.sqrt(((A[:, None] - B[None, :]) ** 2).sum(-1).mean(-1))
    return float(max(d.min(axis=1).max(), d.min(axis=0).max()))


def profiled_score(T, nuisances, obj, observation, loss=None):
    """``inf`` over the sampled orbit of the loss against ``observation``.

    The default loss is the RMS point displacement, which is 1-Lipschitz in the metric
    used by :func:`hausdorff`.
    """
    if loss is None:
        def loss(pred, obs):
            return float(np.sqrt(((pred - obs) ** 2).sum(-1).mean()))
    pts = orbit_points(T, nuisances, obj)
    return float(min(loss(p, np.asarray(observation, float)) for p in pts))


def score_gap_bound(T1, T2, nuisances, obj, lipschitz=1.0, eps=(0.0, 0.0)):
    """Upper bound on ``|s(T1) - s(T2)|`` valid for every observation.

    Returns a dict with the orbit Hausdorff distance and the bound with and without the
    solver-suboptimality term. The bound is observation-independent by construction:
    it is a statement about the candidates, not about a particular measurement.
    """
    A = orbit_points(T1, nuisances, obj)
    B = orbit_points(T2, nuisances, obj)
    d_h = hausdorff(A, B)
    exact = float(lipschitz) * d_h
    return {
        "hausdorff": d_h,
        "bound_exact_solver": exact,
        "bound_with_solver_slack": exact + float(max(eps)),
    }
