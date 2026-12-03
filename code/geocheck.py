"""GeoCheck: the certificate, in one file, with no dependencies beyond numpy.

This is the whole method. It exists so a reader can verify the paper's central claim -- that a residual
re-fit to each candidate is a class invariant of the action error, while a non-re-optimized one is not --
in about a minute, without a GPU, a 3D backbone, or our data.

    weld(P1, P0)                 : robust similarity (RANSAC + Umeyama) putting frame 1 in frame 0
    split_anchor_heldout(...)    : the disjoint partition
    certificate(...)             : c = Ch(That . O0_held, O1_welded) / Ch(O0_held, O1_welded)
    certificate_v2(...)          : decomposed residuals + conditional finite-sample calibration
    optimized_residual(...)      : the WRONG reading -- re-fits SE(3) per candidate; kept so the
                                   collapse is reproducible rather than asserted

The frozen 3D backbone is deliberately NOT here: the certificate consumes point clouds, so the reader
can substitute pi3 / VGGT / GT depth / a stereo rig. `demo.py` supplies synthetic clouds and reproduces
the mechanism figure's contrast.

Conventions. Points are (N,3) float arrays in a common metric frame. An action is a 4x4 SE(3) matrix.
Chamfer is the symmetric mean nearest-neighbour distance, subsampled to `cap` points for O(cap^2) cost.
"""
from dataclasses import dataclass, field

import numpy as np

__all__ = ["chamfer", "trimmed_chamfer", "trimmed_directed_distance", "estimate_normals",
           "point_to_plane", "umeyama",
           "weld", "diagnose_weld",
           "split_anchor_heldout", "apply_T", "certificate", "optimized_residual", "accept",
           "CertificateConfig", "CertificateResult", "CertificateCalibration", "WeldDiagnostics",
           "CertificateContract", "CandidateRanking", "certificate_v2", "rank_certificate_results",
           "estimate_component_scales", "fit_certificate_calibration", "fit_contract_calibration",
           "accept_v2"]


@dataclass
class CertificateConfig:
    """Configuration for the decomposed, calibrated certificate.

    The defaults keep the implementation dependency-free and conservative. ``trim_fraction`` removes
    the largest nearest-neighbour residuals in each direction, which prevents a small occluded patch
    from dominating the score. It must stay below 0.5 so a majority mismatch cannot be hidden.
    """

    cap: int = 600
    seed: int = 0
    trim_fraction: float = 0.0
    residual_mode: str = "symmetric"
    min_points: int = 30
    min_correspondences: int = 8
    min_support_ratio: float = 0.0
    require_weld_quality: bool = False
    require_visibility_quality: bool = False
    center_method: str = "mean"
    center_max_iter: int = 64
    center_tol: float = 1e-8

    def signature(self):
        """Fields that must match between calibration and deployment."""
        return {
            "cap": self.cap,
            "seed": self.seed,
            "trim_fraction": self.trim_fraction,
            "residual_mode": self.residual_mode,
            "center_method": self.center_method,
            "min_points": self.min_points,
            "min_correspondences": self.min_correspondences,
            "min_support_ratio": self.min_support_ratio,
            "require_weld_quality": self.require_weld_quality,
            "require_visibility_quality": self.require_visibility_quality,
        }


@dataclass
class WeldDiagnostics:
    """Observable preconditions for a static-background weld."""

    valid: bool
    reasons: tuple
    inlier_count: int
    inlier_fraction: float
    residual_scene_fraction: float
    planarity_ratio: float


@dataclass
class CertificateResult:
    """Structured output of :func:`certificate_v2`.

    ``raw`` contains metric errors; ``p_values`` and ``normalized`` are populated only after a null
    calibration is supplied. ``accepted`` is therefore ``None`` for an uncalibrated result. A caller
    must never reinterpret an abstention as a rejection or acceptance.
    """

    raw: dict
    nonconformity: dict = field(default_factory=dict)
    normalized: dict = field(default_factory=dict)
    p_values: dict = field(default_factory=dict)
    score: float = float("nan")
    accepted: object = None
    abstained: bool = False
    reasons: tuple = ()
    diagnostics: dict = field(default_factory=dict)


@dataclass(frozen=True)
class CertificateContract:
    """Task semantics fixed before scoring determine which geometric components matter.

    A position task must not inherit false rejections from an irrelevant dense-shape score.  A pose
    task, conversely, must not collapse to its centroid.  ``pareto`` is the scale-free default for a
    multi-component contract: a unique candidate wins only if no other candidate trades a better
    component against a worse one.  ``max`` is available only with candidate-independent component
    scales supplied to :func:`rank_certificate_results`.
    """

    name: str
    components: tuple
    aggregation: str = "single"

    def __post_init__(self):
        components = tuple(self.components)
        if not components or len(set(components)) != len(components):
            raise ValueError("contract components must be non-empty and unique")
        if self.aggregation not in ("single", "pareto", "max"):
            raise ValueError("contract aggregation must be 'single', 'pareto', or 'max'")
        if self.aggregation == "single" and len(components) != 1:
            raise ValueError("single aggregation requires exactly one component")
        object.__setattr__(self, "components", components)

    @classmethod
    def position(cls):
        return cls("position", ("translation",), "single")

    @classmethod
    def orientation(cls):
        return cls("orientation", ("rotation",), "single")

    @classmethod
    def pose(cls):
        return cls("pose", ("translation", "rotation"), "pareto")

    @classmethod
    def geometry(cls):
        return cls("geometry", ("geometry",), "single")


@dataclass
class CandidateRanking:
    """A relative certificate over candidates evaluated on the same observation pair."""

    contract: CertificateContract
    normalized: dict
    aggregate: dict = field(default_factory=dict)
    nondominated: tuple = ()
    winner: object = None
    margin: float = float("nan")
    abstained: bool = False
    reasons: tuple = ()


@dataclass
class CertificateCalibration:
    """Finite-sample upper thresholds estimated from exchangeable null cases."""

    alpha: float
    component_alpha: float
    thresholds: dict
    null_scores: dict
    correction: str = "bonferroni"
    reference_scales: dict = field(default_factory=dict)
    joint_null_scores: object = None
    valid: bool = True
    reasons: tuple = ()
    config_signature: object = None
    studentized: object = None
    n_input: int = 0
    n_usable: int = 0
    n_groups: int = 0
    group_quantile: object = None
    provenance: str = "unspecified"

    def p_value(self, component, value):
        """One-sided conformal p-value: larger residuals are less compatible with the null."""
        scores = np.asarray(self.null_scores[component], float)
        return float((1 + np.count_nonzero(scores >= value)) / (len(scores) + 1))

    def joint_p_value(self, values):
        if self.joint_null_scores is None or not self.reference_scales:
            return None
        joint_value = max(values[k] / self.reference_scales[k] for k in self.thresholds)
        scores = np.asarray(self.joint_null_scores, float)
        return float((1 + np.count_nonzero(scores >= joint_value)) / (len(scores) + 1))

    def to_dict(self):
        return {
            "alpha": self.alpha,
            "component_alpha": self.component_alpha,
            "thresholds": {k: (float(v) if np.isfinite(v) else None)
                           for k, v in self.thresholds.items()},
            "null_scores": {k: np.asarray(v, float).tolist() for k, v in self.null_scores.items()},
            "correction": self.correction,
            "reference_scales": {k: float(v) for k, v in self.reference_scales.items()},
            "joint_null_scores": (None if self.joint_null_scores is None
                                  else np.asarray(self.joint_null_scores, float).tolist()),
            "valid": self.valid,
            "reasons": list(self.reasons),
            "config_signature": self.config_signature,
            "studentized": self.studentized,
            "n_input": self.n_input,
            "n_usable": self.n_usable,
            "n_groups": self.n_groups,
            "group_quantile": self.group_quantile,
            "provenance": self.provenance,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            alpha=float(data["alpha"]), component_alpha=float(data["component_alpha"]),
            thresholds={k: (float(v) if v is not None else float("inf"))
                        for k, v in data["thresholds"].items()},
            null_scores={k: np.asarray(v, float) for k, v in data["null_scores"].items()},
            correction=data.get("correction", "bonferroni"),
            reference_scales={k: float(v) for k, v in data.get("reference_scales", {}).items()},
            joint_null_scores=(None if data.get("joint_null_scores") is None
                               else np.asarray(data["joint_null_scores"], float)),
            valid=bool(data.get("valid", True)), reasons=tuple(data.get("reasons", ())),
            config_signature=data.get("config_signature"), studentized=data.get("studentized"),
            n_input=int(data.get("n_input", 0)), n_usable=int(data.get("n_usable", 0)),
            n_groups=int(data.get("n_groups", 0)), group_quantile=data.get("group_quantile"),
            provenance=data.get("provenance", "unspecified"))


# ----------------------------------------------------------------------------- primitives
def chamfer(A, B, cap=600, seed=0):
    """Symmetric mean nearest-neighbour distance between two clouds."""
    r = np.random.RandomState(seed)
    if len(A) > cap: A = A[r.choice(len(A), cap, replace=False)]
    if len(B) > cap: B = B[r.choice(len(B), cap, replace=False)]
    d = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)
    return float(d.min(1).mean() + d.min(0).mean()) / 2.0


def _points(P, name="points"):
    P = np.asarray(P, float)
    if P.ndim != 2 or P.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3), got {P.shape}")
    if len(P) == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(P).all():
        raise ValueError(f"{name} contains non-finite values")
    return P


def _subsample(P, cap, rng):
    if cap is None or len(P) <= cap:
        return P
    return P[rng.choice(len(P), int(cap), replace=False)]


def _trimmed_mean(values, trim_fraction):
    values = np.sort(np.asarray(values, float))
    if not 0.0 <= trim_fraction < 0.5:
        raise ValueError("trim_fraction must be in [0, 0.5)")
    keep = max(1, int(np.ceil((1.0 - trim_fraction) * len(values))))
    return float(values[:keep].mean())


def trimmed_chamfer(A, B, cap=600, seed=0, trim_fraction=0.1):
    """Visibility-tolerant symmetric Chamfer with the largest residuals trimmed per direction."""
    A, B = _points(A, "A"), _points(B, "B")
    rng = np.random.RandomState(seed)
    A = _subsample(A, cap, rng)
    B = _subsample(B, cap, rng)
    d = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)
    return 0.5 * (_trimmed_mean(d.min(1), trim_fraction)
                  + _trimmed_mean(d.min(0), trim_fraction))


def trimmed_directed_distance(query, reference, cap=600, seed=0, trim_fraction=0.1):
    """Trimmed nearest-neighbour distance from query points to a reference cloud."""
    query, reference = _points(query, "query"), _points(reference, "reference")
    rng = np.random.RandomState(seed)
    query = _subsample(query, cap, rng)
    reference = _subsample(reference, cap, rng)
    distance = np.linalg.norm(query[:, None, :] - reference[None, :, :], axis=-1)
    return _trimmed_mean(distance.min(1), trim_fraction)


def estimate_normals(P, k=16):
    """Estimate unoriented local PCA normals for a surface point cloud."""
    P = _points(P, "P")
    if not 3 <= k < len(P):
        raise ValueError("k must be at least three and smaller than the point count")
    distance = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
    neighbours = np.argpartition(distance, kth=k, axis=1)[:, 1:k + 1]
    normals = np.empty_like(P)
    for i, index in enumerate(neighbours):
        local = P[index] - P[index].mean(0)
        _, _, axes = np.linalg.svd(local, full_matrices=False)
        normals[i] = axes[-1]
    return normals


def point_to_plane(A, B, normals_A, normals_B, cap=600, seed=0, trim_fraction=0.1):
    """Symmetric trimmed point-to-plane residual with fixed nearest-neighbour associations."""
    A, B = _points(A, "A"), _points(B, "B")
    normals_A, normals_B = np.asarray(normals_A, float), np.asarray(normals_B, float)
    if normals_A.shape != A.shape or normals_B.shape != B.shape:
        raise ValueError("normal arrays must match their point-cloud shapes")
    norm_A = np.linalg.norm(normals_A, axis=1, keepdims=True)
    norm_B = np.linalg.norm(normals_B, axis=1, keepdims=True)
    if (norm_A < 1e-12).any() or (norm_B < 1e-12).any():
        raise ValueError("normals must be non-zero")
    normals_A, normals_B = normals_A / norm_A, normals_B / norm_B
    rng = np.random.RandomState(seed)
    if cap is not None and len(A) > cap:
        index = rng.choice(len(A), int(cap), replace=False)
        A, normals_A = A[index], normals_A[index]
    if cap is not None and len(B) > cap:
        index = rng.choice(len(B), int(cap), replace=False)
        B, normals_B = B[index], normals_B[index]
    distance = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)
    nearest_B = distance.argmin(1)
    nearest_A = distance.argmin(0)
    forward = np.abs(np.sum((A - B[nearest_B]) * normals_B[nearest_B], axis=1))
    reverse = np.abs(np.sum((B - A[nearest_A]) * normals_A[nearest_A], axis=1))
    return 0.5 * (_trimmed_mean(forward, trim_fraction)
                  + _trimmed_mean(reverse, trim_fraction))


def _geometric_median(P, max_iter=64, tol=1e-8):
    """Rotation-equivariant robust center (Weiszfeld iterations)."""
    P = _points(P)
    center = P.mean(0)
    scale = max(float(np.linalg.norm(P.max(0) - P.min(0))), 1.0)
    for _ in range(max_iter):
        distance = np.linalg.norm(P - center, axis=1)
        if distance.min() < tol * scale:
            new_center = P[distance.argmin()]
        else:
            weight = 1.0 / np.maximum(distance, tol * scale)
            new_center = (weight[:, None] * P).sum(0) / weight.sum()
        if np.linalg.norm(new_center - center) <= tol * scale:
            return new_center
        center = new_center
    return center


def _object_center(P, config):
    if config.center_method == "mean":
        return P.mean(0)
    if config.center_method == "geometric_median":
        return _geometric_median(P, config.center_max_iter, config.center_tol)
    raise ValueError("center_method must be 'mean' or 'geometric_median'")


def umeyama(src, dst):
    """Least-squares similarity (scale, R, t) mapping src onto dst. Umeyama (1991)."""
    src, dst = _points(src, "src"), _points(dst, "dst")
    if src.shape != dst.shape:
        raise ValueError("src and dst must have equal shapes")
    if len(src) < 3:
        raise ValueError("Umeyama requires at least three correspondences")
    ms, md = src.mean(0), dst.mean(0)
    S, D = src - ms, dst - md
    if np.linalg.matrix_rank(S, tol=1e-10) < 2:
        raise ValueError("Umeyama correspondences are degenerate")
    Sig = (D.T @ S) / len(src)
    U, d, Vt = np.linalg.svd(Sig)
    W = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0: W[2, 2] = -1
    R = U @ W @ Vt
    a = float(np.trace(np.diag(d) @ W) / ((S ** 2).sum() / len(src) + 1e-12))
    return a, R, md - a * R @ ms


def apply_sim(a, R, t, P):
    return (a * (R @ P.T)).T + t


def apply_T(T, P):
    """Apply a 4x4 SE(3) action to (N,3) points."""
    return (T[:3, :3] @ P.T).T + T[:3, 3]


def diagnose_weld(P1, P0, a, R, t, inliers, min_inliers=30,
                  max_residual_scene_fraction=0.02, min_planarity_ratio=0.0):
    """Measure whether a weld is supported well enough to use downstream.

    Planarity is reported unconditionally but is only a rejection criterion when the caller supplies a
    positive ``min_planarity_ratio``. This avoids pretending that one universal planarity threshold is
    calibrated for every correspondence source.
    """
    P1, P0 = _points(P1, "P1"), _points(P0, "P0")
    inliers = np.asarray(inliers, bool)
    if len(inliers) != len(P0):
        raise ValueError("inliers must have one entry per correspondence")
    count = int(inliers.sum())
    scene_scale = float(np.linalg.norm(P0.max(0) - P0.min(0)) + 1e-12)
    if count:
        residual = np.linalg.norm(apply_sim(a, R, t, P1[inliers]) - P0[inliers], axis=1)
        residual_fraction = float(np.median(residual) / scene_scale)
        centered = P0[inliers] - P0[inliers].mean(0)
        singular = np.linalg.svd(centered, compute_uv=False)
        planarity = float(singular[-1] / max(singular[0], 1e-12)) if len(singular) == 3 else 0.0
    else:
        residual_fraction, planarity = float("inf"), 0.0
    reasons = []
    if count < min_inliers:
        reasons.append("insufficient_weld_inliers")
    if residual_fraction > max_residual_scene_fraction:
        reasons.append("high_weld_residual")
    if planarity < min_planarity_ratio:
        reasons.append("degenerate_weld_support")
    return WeldDiagnostics(not reasons, tuple(reasons), count, count / len(P0),
                           residual_fraction, planarity)


def weld(P1, P0, iters=150, thr_frac=0.03, seed=0, return_diagnostics=False,
         min_inliers=30, max_residual_scene_fraction=0.02, min_planarity_ratio=0.0):
    """Put frame 1 into frame 0 using the STATIC scene as the correspondence.

    Two independent reconstructions live in arbitrary similarity frames; the static background is the
    majority, so a robust similarity fit welds them and the movers fall out as outliers. Returns
    (a, R, t, inliers). NOTE the paper's assumption: fixed cameras, enough static NON-PLANAR structure
    (a plane under-determines the rotation -- abstain there; see Limitations).
    """
    P1, P0 = _points(P1, "P1"), _points(P0, "P0")
    if len(P1) != len(P0):
        raise ValueError("weld requires paired static-background correspondences")
    if len(P1) < 3:
        raise ValueError("weld requires at least three correspondences")
    rng = np.random.RandomState(seed)
    n = len(P1)
    thr = thr_frac * float(np.linalg.norm(P0.max(0) - P0.min(0)) + 1e-9)
    best, best_inl = -1, None
    for _ in range(iters):
        idx = rng.choice(n, min(6, n), replace=False)
        try:
            a, R, t = umeyama(P1[idx], P0[idx])
        except Exception:
            continue
        inl = np.linalg.norm(apply_sim(a, R, t, P1) - P0, axis=1) < thr
        if inl.sum() > best:
            best, best_inl = inl.sum(), inl
    if best_inl is None or best_inl.sum() < 3:
        raise ValueError("weld could not find a non-degenerate consensus")
    a, R, t = umeyama(P1[best_inl], P0[best_inl])
    if not return_diagnostics:
        return a, R, t, best_inl
    diagnostics = diagnose_weld(
        P1, P0, a, R, t, best_inl, min_inliers=min_inliers,
        max_residual_scene_fraction=max_residual_scene_fraction,
        min_planarity_ratio=min_planarity_ratio)
    return a, R, t, best_inl, diagnostics


def split_anchor_heldout(O0, frac=0.5, seed=0, mode="random", n_blocks=8,
                         return_indices=False):
    """Random disjoint partition of the object's frame-0 points into (anchor, held-out).

    Disjointness is load-bearing only when the fit is LOCALLY parameterized (Prop. 3'): for a global
    rigid/similarity fit the anchors determine the held-out points and the two readings coincide -- what
    matters there is simply not re-fitting to the candidate. Kept general because deformable and
    flow-based alignments are exactly the case where it does matter.
    """
    O0 = _points(O0, "O0")
    if not 0.0 < frac < 1.0:
        raise ValueError("frac must be strictly between zero and one")
    rng = np.random.RandomState(seed)
    if mode == "random":
        p = rng.permutation(len(O0))
        k = min(len(O0) - 1, max(1, int(round(frac * len(O0)))))
        anchor_idx, held_idx = p[:k], p[k:]
    elif mode == "spatial":
        if n_blocks < 2:
            raise ValueError("n_blocks must be at least two")
        centered = O0 - O0.mean(0)
        _, _, axes = np.linalg.svd(centered, full_matrices=False)
        order = np.argsort(centered @ axes[0])
        blocks = [b for b in np.array_split(order, min(n_blocks, len(O0))) if len(b)]
        block_order = rng.permutation(len(blocks))
        target = frac * len(O0)
        selected, count = [], 0
        for block_id in block_order:
            if not selected or count < target:
                selected.append(int(block_id))
                count += len(blocks[block_id])
        if len(selected) == len(blocks):
            selected.pop()
        selected = set(selected)
        anchor_idx = np.concatenate([b for i, b in enumerate(blocks) if i in selected])
        held_idx = np.concatenate([b for i, b in enumerate(blocks) if i not in selected])
    else:
        raise ValueError("mode must be 'random' or 'spatial'")
    if return_indices:
        return anchor_idx, held_idx
    return O0[anchor_idx], O0[held_idx]


# ----------------------------------------------------------------------------- the two readings
def certificate(That, O0_held, O1_welded, cap=600, seed=0):
    """THE READING. c = Ch(That . O0_held, O1) / Ch(O0_held, O1).

    Numerator: transport the held-out points by the CANDIDATE and score against the observation.
    Denominator: the no-motion baseline, which makes c scale-invariant and gives it its meaning --
    c < 1 iff the action explains the motion better than assuming none.

    Nothing is optimized here. That is the point: c is not the quantity any aligner minimized, so it is
    a genuine prediction error rather than a fitness.

    SCOPE (measured, see the paper): rho=1 is calibrated on TRANSLATION-dominated error. For a
    first-moment-preserving error (in-place rotation) the denominator is inflated by the object's own
    travel and c stays below 1 even at 90 deg -- there, rank (argmin c / top-k), do not threshold.
    """
    den = chamfer(O0_held, O1_welded, cap=cap, seed=seed)
    if den < 1e-9:
        return float("inf")          # no motion to explain: abstain upstream
    return chamfer(apply_T(That, O0_held), O1_welded, cap=cap, seed=seed) / den


def _validate_action(T):
    T = np.asarray(T, float)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError("That must be a finite 4x4 matrix")
    if not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError("That must be a homogeneous transform")
    if not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5):
        raise ValueError("That rotation must be orthonormal")
    if np.linalg.det(T[:3, :3]) < 0.0:
        raise ValueError("That rotation must be proper")
    return T


def _masked_points(P, visibility, name):
    P = _points(P, name)
    if visibility is None:
        return P
    visibility = np.asarray(visibility, bool)
    if visibility.shape != (len(P),):
        raise ValueError(f"{name} visibility mask has the wrong shape")
    return P[visibility]


def _quality_status(quality):
    if quality is None:
        return None, ()
    if hasattr(quality, "valid"):
        return bool(quality.valid), tuple(getattr(quality, "reasons", ()))
    if isinstance(quality, dict):
        return bool(quality.get("valid")), tuple(quality.get("reasons", ()))
    raise ValueError("quality diagnostics must expose 'valid' and optional 'reasons'")


def _rotation_residual(R, centered0, centered1, symmetries, config):
    if symmetries is None:
        symmetries = np.eye(3)[None]
    symmetries = np.asarray(symmetries, float)
    if symmetries.ndim == 2:
        symmetries = symmetries[None]
    if symmetries.ndim != 3 or symmetries.shape[1:] != (3, 3):
        raise ValueError("symmetries must have shape (K, 3, 3)")
    values = []
    for symmetry in symmetries:
        if not np.allclose(symmetry.T @ symmetry, np.eye(3), atol=1e-5):
            raise ValueError("every symmetry must be an orthonormal rotation")
        if not np.isclose(np.linalg.det(symmetry), 1.0, atol=1e-5):
            raise ValueError("every symmetry must be a proper rotation with determinant +1")
        predicted = (R @ symmetry @ centered0.T).T
        values.append(_cloud_residual(predicted, centered1, config))
    return float(min(values)), int(np.argmin(values))


def _cloud_residual(predicted, observed, config):
    if config.residual_mode == "symmetric":
        return trimmed_chamfer(
            predicted, observed, cap=config.cap, seed=config.seed,
            trim_fraction=config.trim_fraction)
    if config.residual_mode == "observation":
        return trimmed_directed_distance(
            observed, predicted, cap=config.cap, seed=config.seed,
            trim_fraction=config.trim_fraction)
    raise ValueError("residual_mode must be 'symmetric' or 'observation'")


def _surface_residual(R, predicted_center, centered0, points1, normals0, normals1,
                      symmetries, config):
    if symmetries is None:
        symmetries = np.eye(3)[None]
    symmetries = np.asarray(symmetries, float)
    if symmetries.ndim == 2:
        symmetries = symmetries[None]
    values = []
    for symmetry in symmetries:
        rotation = R @ symmetry
        predicted = predicted_center + (rotation @ centered0.T).T
        predicted_normals = (rotation @ normals0.T).T
        values.append(point_to_plane(
            predicted, points1, predicted_normals, normals1, cap=config.cap,
            seed=config.seed, trim_fraction=config.trim_fraction))
    return float(min(values)), int(np.argmin(values))


def certificate_v2(That, O0, O1_welded, calibration=None, config=None,
                   symmetries=None, visibility0=None, visibility1=None,
                   correspondences=None, normals0=None, normals1=None,
                   weld_quality=None, visibility_quality=None, component_scales=None):
    """Decomposed, uncertainty-calibrated action certificate.

    The action and all associations are frozen before this function is called. The three core
    nonconformity scores are:

    ``translation``
        Error between object centers after applying the candidate.
    ``rotation``
        Translation-free dense residual, minimized over supplied geometric symmetries.
    ``geometry``
        Visibility-tolerant full rigid prediction residual.

    Optional candidate-independent correspondences add a fourth score. No no-motion denominator is
    used, so a large translation cannot hide an in-place rotation and near-zero motion is not singular.
    A calibration made from exchangeable null cases turns the scores into finite-sample p-values and an
    accept/reject decision. Same-frame replicas are not automatically exchangeable with cross-frame
    successful actions.
    """
    config = CertificateConfig() if config is None else config
    That = _validate_action(That)
    original0, original1 = _points(O0, "O0"), _points(O1_welded, "O1_welded")
    points0 = _masked_points(original0, visibility0, "O0")
    points1 = _masked_points(original1, visibility1, "O1_welded")

    reasons = []
    if len(points0) < config.min_points or len(points1) < config.min_points:
        reasons.append("insufficient_object_points")
    support_ratio = min(len(points0), len(points1)) / max(len(points0), len(points1))
    if not 0.0 <= config.min_support_ratio <= 1.0:
        raise ValueError("min_support_ratio must be in [0, 1]")
    if support_ratio < config.min_support_ratio:
        reasons.append("support_mismatch")
    weld_valid, weld_reasons = _quality_status(weld_quality)
    if config.require_weld_quality and weld_valid is None:
        reasons.append("missing_weld_quality")
    elif weld_valid is False:
        reasons.extend(weld_reasons or ("invalid_weld",))
    visibility_valid, visibility_reasons = _quality_status(visibility_quality)
    if config.require_visibility_quality and visibility_valid is None:
        reasons.append("missing_visibility_quality")
    elif visibility_valid is False:
        reasons.extend(visibility_reasons or ("invalid_visibility",))
    signature = config.signature()
    studentized = bool(component_scales)
    if calibration is not None:
        if not calibration.valid:
            reasons.extend(("invalid_calibration",) + tuple(calibration.reasons))
        if calibration.config_signature is None:
            reasons.append("unbound_calibration_config")
        elif calibration.config_signature != signature:
            reasons.append("calibration_config_mismatch")
        if calibration.studentized is not None and calibration.studentized != studentized:
            reasons.append("calibration_studentization_mismatch")
    if reasons:
        return CertificateResult(
            raw={}, abstained=True, reasons=tuple(dict.fromkeys(reasons)),
            diagnostics={"n0": len(points0), "n1": len(points1),
                         "support_ratio": support_ratio, "config_signature": signature,
                         "studentized": studentized})

    center0 = _object_center(points0, config)
    center1 = _object_center(points1, config)
    predicted_center = That[:3, :3] @ center0 + That[:3, 3]
    translation = float(np.linalg.norm(predicted_center - center1))

    centered0, centered1 = points0 - center0, points1 - center1
    rotation, symmetry_index = _rotation_residual(
        That[:3, :3], centered0, centered1, symmetries, config)
    predicted = apply_T(That, points0)
    geometry = _cloud_residual(predicted, points1, config)
    raw = {"translation": translation, "rotation": rotation, "geometry": geometry}

    if (normals0 is None) != (normals1 is None):
        raise ValueError("normals0 and normals1 must be supplied together")
    surface_symmetry_index = None
    if normals0 is not None:
        normals0 = np.asarray(normals0, float)
        normals1 = np.asarray(normals1, float)
        if normals0.shape != original0.shape or normals1.shape != original1.shape:
            raise ValueError("normal arrays must match the original point-cloud shapes")
        if visibility0 is not None:
            normals0 = normals0[np.asarray(visibility0, bool)]
        if visibility1 is not None:
            normals1 = normals1[np.asarray(visibility1, bool)]
        norm0 = np.linalg.norm(normals0, axis=1, keepdims=True)
        norm1 = np.linalg.norm(normals1, axis=1, keepdims=True)
        if (norm0 < 1e-12).any() or (norm1 < 1e-12).any():
            raise ValueError("normals must be non-zero")
        normals0, normals1 = normals0 / norm0, normals1 / norm1
        surface, surface_symmetry_index = _surface_residual(
            That[:3, :3], predicted_center, centered0, points1, normals0, normals1,
            symmetries, config)
        raw["surface"] = surface

    if correspondences is not None:
        if len(correspondences) != 2:
            raise ValueError("correspondences must be paired indices or paired (N, 3) points")
        source_corr = np.asarray(correspondences[0])
        target_corr = np.asarray(correspondences[1])
        if source_corr.ndim == 2 or target_corr.ndim == 2:
            source_points = _points(source_corr, "correspondence source points")
            target_points = _points(target_corr, "correspondence target points")
            if source_points.shape != target_points.shape:
                raise ValueError("correspondence point arrays must have equal shapes")
        else:
            source_idx = np.asarray(source_corr, int)
            target_idx = np.asarray(target_corr, int)
            if source_idx.shape != target_idx.shape or source_idx.ndim != 1:
                raise ValueError("correspondence index arrays must be one-dimensional and equally sized")
            if ((source_idx < 0).any() or (source_idx >= len(original0)).any()
                    or (target_idx < 0).any() or (target_idx >= len(original1)).any()):
                raise ValueError("correspondence index out of range")
            source_points, target_points = original0[source_idx], original1[target_idx]
        if len(source_points) < config.min_correspondences:
            return CertificateResult(
                raw=raw, abstained=True, reasons=("insufficient_correspondences",),
                diagnostics={"n0": len(points0), "n1": len(points1),
                             "n_correspondences": len(source_points)})
        error = np.linalg.norm(
            apply_T(That, source_points) - target_points, axis=1)
        raw["correspondence"] = _trimmed_mean(error, config.trim_fraction)

    diagnostics = {
        "n0": len(points0), "n1": len(points1),
        "support_ratio": support_ratio,
        "center0": center0, "center1": center1,
        "predicted_center": predicted_center,
        "symmetry_index": symmetry_index,
        "surface_symmetry_index": surface_symmetry_index,
        "config_signature": signature,
        "studentized": studentized,
    }
    component_scales = {} if component_scales is None else dict(component_scales)
    nonconformity = {}
    for component, value in raw.items():
        scale = float(component_scales.get(component, 1.0))
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"component scale for '{component}' must be finite and positive")
        nonconformity[component] = float(value / scale)
    diagnostics["component_scales"] = component_scales
    result = CertificateResult(raw=raw, nonconformity=nonconformity, diagnostics=diagnostics)
    if calibration is None:
        return result

    missing = [component for component in calibration.thresholds if component not in raw]
    if missing:
        result.abstained = True
        result.reasons = tuple(f"missing_{component}_score" for component in missing)
        return result
    for component, threshold in calibration.thresholds.items():
        value = nonconformity[component]
        result.p_values[component] = calibration.p_value(component, value)
        if np.isinf(threshold):
            result.normalized[component] = 0.0
        elif threshold <= 0.0:
            result.normalized[component] = 0.0 if value <= 0.0 else float("inf")
        else:
            result.normalized[component] = float(value / threshold)
    result.score = float(max(result.normalized.values()))
    joint_p = calibration.joint_p_value(nonconformity)
    if joint_p is not None:
        result.p_values["joint"] = joint_p
    result.accepted = bool(all(
        nonconformity[component] <= threshold
        for component, threshold in calibration.thresholds.items()))
    return result


def rank_certificate_results(results, contract, component_scales=None, tie_tolerance=1e-12):
    """Rank same-observation candidates under a task contract without an absolute threshold.

    ``results`` maps candidate identifiers to uncalibrated :class:`CertificateResult` objects.  A
    one-component contract chooses the smallest score.  A Pareto contract returns a winner only when
    exactly one candidate is nondominated.  A max contract minimizes the worst normalized component
    and requires scales fixed independently of the candidates (physical task tolerances or null
    self-consistency scales).  It is invalid to normalize by the candidate pool itself.
    """
    if not isinstance(contract, CertificateContract):
        raise TypeError("contract must be a CertificateContract")
    if not isinstance(results, dict) or not results:
        raise ValueError("results must be a non-empty candidate mapping")
    if not np.isfinite(tie_tolerance) or tie_tolerance < 0.0:
        raise ValueError("tie_tolerance must be finite and non-negative")
    scales = {} if component_scales is None else dict(component_scales)
    if contract.aggregation == "max":
        missing_scales = [component for component in contract.components if component not in scales]
        if missing_scales:
            raise ValueError("max aggregation requires candidate-independent scales for every component")

    normalized, reasons = {}, []
    for candidate, result in results.items():
        if not isinstance(result, CertificateResult):
            raise TypeError("every candidate value must be a CertificateResult")
        if result.abstained:
            reasons.append(f"candidate_{candidate}_abstained")
            continue
        # Start from metric scores so an earlier certificate_v2 studentization cannot be applied twice.
        source = result.raw
        missing = [component for component in contract.components if component not in source]
        if missing:
            reasons.extend(f"candidate_{candidate}_missing_{component}" for component in missing)
            continue
        row = {}
        for component in contract.components:
            scale = float(scales.get(component, 1.0))
            if not np.isfinite(scale) or scale <= 0.0:
                raise ValueError(f"scale for '{component}' must be finite and positive")
            value = float(source[component])
            if not np.isfinite(value):
                reasons.append(f"candidate_{candidate}_nonfinite_{component}")
                continue
            row[component] = value / scale
        if len(row) == len(contract.components):
            normalized[candidate] = row
    if reasons:
        return CandidateRanking(
            contract=contract, normalized=normalized, abstained=True,
            reasons=tuple(dict.fromkeys(reasons)))

    candidates = list(results)
    if contract.aggregation == "pareto":
        nondominated = []
        for candidate in candidates:
            current = normalized[candidate]
            dominated = False
            for opponent in candidates:
                if opponent == candidate:
                    continue
                other = normalized[opponent]
                no_worse = all(
                    other[component] <= current[component] + tie_tolerance
                    for component in contract.components)
                strictly_better = any(
                    other[component] < current[component] - tie_tolerance
                    for component in contract.components)
                if no_worse and strictly_better:
                    dominated = True
                    break
            if not dominated:
                nondominated.append(candidate)
        if len(nondominated) == 1:
            return CandidateRanking(
                contract=contract, normalized=normalized,
                nondominated=tuple(nondominated), winner=nondominated[0])
        return CandidateRanking(
            contract=contract, normalized=normalized, nondominated=tuple(nondominated),
            abstained=True, reasons=("ambiguous_pareto_front",))

    if contract.aggregation == "single":
        component = contract.components[0]
        aggregate = {candidate: normalized[candidate][component] for candidate in candidates}
    else:
        aggregate = {
            candidate: max(normalized[candidate][component] for component in contract.components)
            for candidate in candidates
        }
    ordered = sorted(aggregate, key=aggregate.get)
    best_value = aggregate[ordered[0]]
    tied = [candidate for candidate in ordered
            if abs(aggregate[candidate] - best_value) <=
            tie_tolerance * max(1.0, abs(best_value))]
    if len(tied) != 1:
        return CandidateRanking(
            contract=contract, normalized=normalized, aggregate=aggregate,
            nondominated=tuple(tied), abstained=True, reasons=("ambiguous_candidate_tie",))
    margin = (float("inf") if len(ordered) == 1
              else float(aggregate[ordered[1]] - aggregate[ordered[0]]))
    return CandidateRanking(
        contract=contract, normalized=normalized, aggregate=aggregate,
        nondominated=(ordered[0],), winner=ordered[0], margin=margin)


def estimate_component_scales(results, components=("translation", "rotation", "geometry"),
                              statistic="median", min_scale=1e-12):
    """Estimate candidate-independent per-object noise scales from self-consistency results.

    The input must contain only repeated reconstructions or other null cases produced without looking
    at the candidate being verified. Dividing by a scale estimated from the candidate residual itself
    would erase the error and is explicitly invalid.
    """
    scales = {}
    for component in components:
        values = np.asarray([
            result.raw.get(component, float("nan")) for result in results if not result.abstained
        ], float)
        values = values[np.isfinite(values)]
        if not len(values):
            raise ValueError(f"no finite self-consistency scores for component '{component}'")
        if statistic == "median":
            value = np.median(values)
        elif statistic == "mean":
            value = np.mean(values)
        else:
            raise ValueError("statistic must be 'median' or 'mean'")
        scales[component] = float(max(value, min_scale))
    return scales


def _conformal_upper_threshold(scores, alpha):
    scores = np.sort(np.asarray(scores, float))
    if len(scores) == 0 or not np.isfinite(scores).all():
        raise ValueError("calibration scores must be finite and non-empty")
    rank = int(np.ceil((len(scores) + 1) * (1.0 - alpha)))
    if rank > len(scores):
        return float("inf")
    return float(scores[max(rank - 1, 0)])


def fit_certificate_calibration(results, alpha=0.05,
                                components=("translation", "rotation", "geometry"),
                                correction="bonferroni", joint_reference_quantile=0.9,
                                provenance="unspecified", groups=None, group_quantile=1.0):
    """Fit finite-sample thresholds from exchangeable null/self-consistency results.

    With the default Bonferroni correction, each component receives ``alpha / K`` and the conjunction
    controls family-wise false rejection only when calibration nulls and deployment successes are
    exchangeable. When deployment is to a new task or object, pass a task label for every result via
    ``groups``. Scores are then aggregated within each calibration group before conformal ranking;
    ``group_quantile=1`` (the default) uses the group maximum and controls rejection of any member of an
    exchangeable deployment group. Lower quantiles are descriptive rather than a simultaneous group
    guarantee. Same-frame identity replicas do not automatically satisfy exchangeability for cross-frame
    robot actions. ``provenance`` records how the nulls were obtained so experiments cannot silently
    relabel oracle-success calibration as label-free.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")
    results = list(results)
    components = tuple(components)
    if not components:
        raise ValueError("at least one component is required")
    if not 0.5 <= joint_reference_quantile < 1.0:
        raise ValueError("joint_reference_quantile must be in [0.5, 1.0)")
    if not 0.0 < group_quantile <= 1.0:
        raise ValueError("group_quantile must be in (0, 1]")
    if groups is not None:
        groups = list(groups)
        if len(groups) != len(results):
            raise ValueError("groups must have one label per calibration result")
    if correction == "bonferroni":
        component_alpha = alpha / len(components)
    elif correction == "none":
        component_alpha = alpha
    elif correction == "joint":
        component_alpha = alpha
    else:
        raise ValueError("correction must be 'joint', 'bonferroni', or 'none'")
    aligned_rows, usable_results, usable_groups = [], [], []
    for index, result in enumerate(results):
        if result.abstained:
            continue
        source = result.nonconformity if result.nonconformity else result.raw
        row = [source.get(component, float("nan")) for component in components]
        if np.isfinite(row).all():
            aligned_rows.append(row)
            usable_results.append(result)
            if groups is not None:
                usable_groups.append(groups[index])
    if not aligned_rows:
        raise ValueError("no jointly finite null scores for the requested components")
    aligned_rows = np.asarray(aligned_rows, float)
    n_groups = 0
    if groups is not None:
        group_order = list(dict.fromkeys(usable_groups))
        grouped_rows = []
        usable_groups_array = np.asarray(usable_groups, object)
        for group in group_order:
            members = aligned_rows[usable_groups_array == group]
            grouped_rows.append(np.quantile(
                members, group_quantile, axis=0, method="higher"))
        aligned_rows = np.asarray(grouped_rows, float)
        n_groups = len(group_order)
    null_scores = {
        component: aligned_rows[:, index]
        for index, component in enumerate(components)
    }
    reference_scales, joint_null_scores = {}, None
    if correction == "joint":
        n = min(len(values) for values in null_scores.values())
        if n < 4:
            raise ValueError("joint calibration requires at least four null cases")
        reference_index = np.arange(0, n, 2)
        joint_index = np.arange(1, n, 2)
        reference_scales = {
            component: float(max(np.quantile(
                values[reference_index], joint_reference_quantile, method="higher"), 1e-12))
            for component, values in null_scores.items()
        }
        joint_null_scores = np.asarray([
            max(null_scores[component][i] / reference_scales[component]
                for component in components)
            for i in joint_index
        ], float)
        joint_threshold = _conformal_upper_threshold(joint_null_scores, alpha)
        thresholds = {
            component: reference_scales[component] * joint_threshold
            for component in components
        }
    else:
        thresholds = {
            component: _conformal_upper_threshold(values, component_alpha)
            for component, values in null_scores.items()
        }
    reasons = []
    signatures = [result.diagnostics.get("config_signature") for result in usable_results]
    if any(signature is None for signature in signatures):
        config_signature = None
        reasons.append("missing_calibration_config_signature")
    else:
        config_signature = signatures[0]
        if any(signature != config_signature for signature in signatures[1:]):
            config_signature = None
            reasons.append("mixed_calibration_configs")
    studentized_flags = [bool(result.diagnostics.get("studentized", False))
                         for result in usable_results]
    studentized = studentized_flags[0]
    if any(flag != studentized for flag in studentized_flags[1:]):
        studentized = None
        reasons.append("mixed_calibration_studentization")
    if any(not np.isfinite(threshold) for threshold in thresholds.values()):
        reasons.append("insufficient_nulls_for_finite_threshold")
    return CertificateCalibration(
        alpha=float(alpha), component_alpha=float(component_alpha), thresholds=thresholds,
        null_scores=null_scores, correction=correction, reference_scales=reference_scales,
        joint_null_scores=joint_null_scores, valid=not reasons, reasons=tuple(reasons),
        config_signature=config_signature, studentized=studentized,
        n_input=len(results), n_usable=len(usable_results), n_groups=n_groups,
        group_quantile=(float(group_quantile) if groups is not None else None),
        provenance=str(provenance))


def fit_contract_calibration(results, contract, alpha=0.05, correction="bonferroni",
                             provenance="unspecified", groups=None, group_quantile=1.0,
                             joint_reference_quantile=0.9):
    """Fit an absolute decision only for components declared by a task contract.

    Relative candidate ranking does not require this function.  Cross-task absolute decisions should
    pass task/object labels through ``groups``; if too few independent groups exist, the returned
    calibration is invalid and :func:`certificate_v2` abstains.
    """
    if not isinstance(contract, CertificateContract):
        raise TypeError("contract must be a CertificateContract")
    if len(contract.components) == 1 and correction == "bonferroni":
        correction = "none"
    return fit_certificate_calibration(
        results, alpha=alpha, components=contract.components, correction=correction,
        joint_reference_quantile=joint_reference_quantile, provenance=provenance,
        groups=groups, group_quantile=group_quantile)


def accept_v2(result):
    """Return a calibrated decision; raise rather than silently treating abstention as rejection."""
    if result.abstained:
        raise ValueError(f"certificate abstained: {', '.join(result.reasons)}")
    if result.accepted is None:
        raise ValueError("certificate result is not calibrated")
    return bool(result.accepted)


def optimized_residual(That, O0, O1_welded, iters=40, cap=600, seed=0, restarts=3):
    """THE WRONG READING, kept so the collapse is reproducible.

    Re-fits a free SE(3) to each candidate (trimmed ICP) and returns the converged residual. Because the
    action error T^-1 That is itself an SE(3) element, the re-fit absorbs it: the converged value is a
    CLASS INVARIANT of the error and is (near) identical for every candidate.

    The baseline must actually CONVERGE for the collapse to be visible -- an under-converged ICP leaves
    residual information behind and flatters the wrong reading (the first version of this file did
    exactly that: 5x residual spread across candidates, and the 8-way "ICP" scored 0.92 instead of the
    paper's 0.185). So: centroid pre-alignment, multiple restarts, and a convergence check. Making the
    baseline STRONGER is the honest direction here -- it is the thing we claim beats us when read wrong.
    """
    best = None
    for rs in range(restarts):
        src = apply_T(That, O0)
        if rs > 0:                                   # restart from a centroid pre-alignment
            src = src + (O1_welded.mean(0) - src.mean(0))
            if rs > 1:                               # and from a small random kick, to escape a basin
                src = src + np.random.RandomState(seed + rs).randn(3) * 0.01
        prev = None
        for _ in range(iters):
            d = np.linalg.norm(src[:, None, :] - O1_welded[None, :, :], axis=-1)
            nn = d.argmin(1); res = d.min(1)
            keep = res <= np.quantile(res, 0.8)      # trim 20% worst -> a STRONGER baseline
            a, R, t = umeyama(src[keep], O1_welded[nn[keep]])
            src = apply_sim(a, R, t, src)
            cur = float(res.mean())
            if prev is not None and abs(prev - cur) < 1e-6: break     # converged
            prev = cur
        v = chamfer(src, O1_welded, cap=cap, seed=seed)
        best = v if best is None else min(best, v)
    return best


def accept(c, rho=1.0):
    """Pre-registered rule. NOTE: c <= rho is NECESSARY, NOT SUFFICIENT for success -- a wrong action
    that still carries the object roughly toward the observation can pass. This is a test statistic,
    never a safety guarantee."""
    return bool(c <= rho)
