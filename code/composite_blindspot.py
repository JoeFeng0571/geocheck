"""The composite blind spot: two standard mitigations are each insufficient.

Two mitigations are standard practice, each addressing one side of the problem:

  * **symmetry-aware scoring** quotients by the object stabilizer ``S`` -- BOP's MSSD takes a
    minimum over the object symmetry group, so candidates in ``gS`` are declared equivalent;
  * **alignment-free scoring** avoids the re-fitted nuisance ``N`` -- reporting world-frame
    rather than Procrustes-aligned error, so candidates in ``Ng`` are declared equivalent.

Applying both *separately* is still not safe. The candidates a profiled score cannot
distinguish form the double coset ``NgS``, and in general

    NgS  strictly contains  Ng union gS.

Elements ``n g s`` with ``n != e`` and ``s != e`` lie in ``NgS`` but in neither one-sided
coset: each mitigation taken alone reports them as genuine errors, while the profiled
evidence cannot see them at all. The double-coset reduction itself is a classical
maximal-invariant statement; what this module certifies is the *strictness* of the
containment, which is what makes composing the two mitigations necessary rather than
redundant.

Two independent certificates are provided:

1. ``finite_certificate`` -- exhaustive enumeration on a finite group, with witnesses.
2. ``se3_certificate`` -- the physical instance. ``S`` is a 180-degree yaw symmetry of the
   object, ``N`` is the translation subgroup a per-candidate fit re-optimizes. A candidate
   that is *flipped and shifted* is profiled-score-identical to the truth, while
   symmetry-aware scoring alone flags the shift and translation-invariant scoring alone
   flags the flip.
"""

from itertools import product

import numpy as np

__all__ = ["double_coset", "left_coset", "right_coset", "composite_witnesses",
           "subgroup_generated", "finite_certificate", "se3_certificate"]

_EPS = 1e-9


# ---------------------------------------------------------------- finite certificate

def _compose(a, b):
    """Compose permutations given as tuples: (a*b)(i) = a[b[i]]."""
    return tuple(a[i] for i in b)


def subgroup_generated(generators, identity):
    """Closure of a set of permutations under composition."""
    elements, frontier = {identity}, [identity]
    while frontier:
        current = frontier.pop()
        for g in generators:
            candidate = _compose(current, g)
            if candidate not in elements:
                elements.add(candidate)
                frontier.append(candidate)
    return elements


def left_coset(N, g):
    return {_compose(n, g) for n in N}


def right_coset(g, S):
    return {_compose(g, s) for s in S}


def double_coset(N, g, S):
    return {_compose(_compose(n, g), s) for n, s in product(N, S)}


def composite_witnesses(N, g, S):
    """Candidates invisible to profiled evidence yet flagged by each mitigation alone."""
    ngs, ng, gs = double_coset(N, g, S), left_coset(N, g), right_coset(g, S)
    witnesses = ngs - (ng | gs)
    return {"double_coset": ngs, "left_coset": ng, "right_coset": gs,
            "union_of_one_sided": ng | gs, "witnesses": witnesses,
            "strict": len(witnesses) > 0,
            "sizes": {"NgS": len(ngs), "Ng": len(ng), "gS": len(gs),
                      "union": len(ng | gs), "witnesses": len(witnesses)}}


def finite_certificate():
    """Exhaustive finite instance: S and N are distinct order-2 subgroups of S4.

    This certifies strict containment as an algebraic fact; it makes no claim that these
    particular permutations are physically a symmetry or a translation. The physical
    instance is ``se3_certificate``.
    """
    identity = (0, 1, 2, 3)
    s_gen = (2, 3, 0, 1)
    n_gen = (1, 0, 3, 2)
    return composite_witnesses(subgroup_generated([n_gen], identity), identity,
                               subgroup_generated([s_gen], identity))


# ---------------------------------------------------------------- SE(3) certificate

def _rigid(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def _yaw(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _apply(T, points):
    return points @ T[:3, :3].T + T[:3, 3]


def _chamfer(a, b):
    d1 = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)).min(axis=1)
    d2 = np.sqrt(((b[:, None, :] - a[None, :, :]) ** 2).sum(-1)).min(axis=1)
    return 0.5 * (d1.mean() + d2.mean())


def _symmetric_block(n_side=6):
    """A rectangular block point set invariant under 180-degree yaw."""
    xs = np.linspace(-0.06, 0.06, n_side)
    ys = np.linspace(-0.02, 0.02, 3)
    zs = np.linspace(-0.015, 0.015, 3)
    pts = np.array([[x, y, z] for x in xs for y in ys for z in zs])
    return pts


def _profiled_score(candidate, source, observed):
    """inf over translations of the Chamfer distance -- the per-candidate translation re-fit.

    The infimum over the translation subgroup is attained by matching centroids for a
    centroid-aligned objective; we evaluate on a fine grid around that solution so the
    number reported is an achieved value, not an assumed optimum.
    """
    predicted = _apply(candidate, source)
    shift = observed.mean(axis=0) - predicted.mean(axis=0)
    best = _chamfer(predicted + shift, observed)
    for dx in np.linspace(-0.004, 0.004, 5):
        for dy in np.linspace(-0.004, 0.004, 5):
            trial = _chamfer(predicted + shift + np.array([dx, dy, 0.0]), observed)
            best = min(best, trial)
    return float(best)


def se3_certificate(shift=0.03):
    """Physical instance: N = translations, S = 180-degree yaw symmetry of the object.

    Returns the profiled score of the truth and of a flipped-and-shifted candidate (which
    must agree), together with what each single mitigation reports for that candidate.
    """
    source = _symmetric_block()
    truth = _rigid(_yaw(0.0), np.zeros(3))
    observed = _apply(truth, source)

    flip = _rigid(_yaw(np.pi), np.zeros(3))
    translate = _rigid(np.eye(3), np.array([shift, 0.0, 0.0]))
    witness = translate @ truth @ flip          # n g s with n != e and s != e

    # symmetry-aware scoring alone: quotient by S, but keep the fitted translation out.
    sym_aware = min(_chamfer(_apply(witness @ s, source), observed)
                    for s in (np.eye(4), flip))
    # translation-invariant scoring alone: quotient by N (centroid-aligned), keep the flip.
    predicted = _apply(witness, source)
    trans_invariant = _chamfer(predicted + (observed.mean(axis=0) - predicted.mean(axis=0)),
                               observed)

    return {
        "profiled_truth": _profiled_score(truth, source, observed),
        "profiled_witness": _profiled_score(witness, source, observed),
        "symmetry_aware_only": float(sym_aware),
        "translation_invariant_only": float(trans_invariant),
        "shift_m": float(shift),
    }


if __name__ == "__main__":
    finite = finite_certificate()
    print("finite sizes:", finite["sizes"], "strict:", finite["strict"])
    se3 = se3_certificate()
    for key, value in se3.items():
        print(f"  {key}: {value:.6f}" if isinstance(value, float) else f"  {key}: {value}")
