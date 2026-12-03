"""Frozen, label-free predictor for geometric verification regimes."""

from dataclasses import asdict, dataclass
from enum import Enum

import numpy as np


RANK_TOLERANCE = 1e-8
RESOLUTION_THRESHOLD = 1.2


class BoundaryRegime(str, Enum):
    IDENTIFIABILITY_FAIL = "IDENTIFIABILITY_FAIL"
    ABSTAIN_GAUGE = "ABSTAIN_GAUGE"
    ABSTAIN_OBSERVATION = "ABSTAIN_OBSERVATION"
    SIMPLE_SUFFICIENT = "SIMPLE_SUFFICIENT"
    DENSE_POTENTIAL = "DENSE_POTENTIAL"
    BELOW_RESOLUTION = "BELOW_RESOLUTION"


@dataclass(frozen=True)
class BoundaryDiagnostics:
    identifiability_gain: float
    gauge_ratio: float
    observation_ratio: float
    simple_ratio: float
    dense_ratio: float
    exact_same_coset: bool = False

    def __post_init__(self):
        values = (self.identifiability_gain, self.gauge_ratio, self.observation_ratio,
                  self.simple_ratio, self.dense_ratio)
        if not all(np.isfinite(value) and value >= 0 for value in values):
            raise ValueError("all diagnostic ratios must be finite and nonnegative")


@dataclass(frozen=True)
class BoundaryPrediction:
    regime: BoundaryRegime
    diagnostics: BoundaryDiagnostics
    active_rule: str
    rank_tolerance: float = RANK_TOLERANCE
    resolution_threshold: float = RESOLUTION_THRESHOLD

    def to_dict(self):
        payload = asdict(self)
        payload["regime"] = self.regime.value
        return payload


@dataclass(frozen=True)
class FiniteDifferenceAudit:
    """Black-box estimate of the residual action operator after nuisance fitting."""

    operator: np.ndarray
    projected_operator: np.ndarray
    relative_step_disagreement: np.ndarray
    steps: np.ndarray
    stable: bool
    evaluations: int


def smallest_gain(operator, task_basis):
    operator = np.asarray(operator, dtype=float)
    task_basis = np.asarray(task_basis, dtype=float)
    if operator.ndim != 2 or task_basis.ndim != 2:
        raise ValueError("operator and task_basis must be matrices")
    if operator.shape[1] != task_basis.shape[0] or task_basis.shape[1] == 0:
        raise ValueError("incompatible or empty task basis")
    projected = operator @ task_basis
    singular = np.linalg.svd(projected, compute_uv=False)
    return float(singular[-1])


def identifiability_gain(action_jacobian, nuisance_jacobian, task_basis,
                         estimator_operator=None):
    action = np.asarray(action_jacobian, dtype=float)
    nuisance = np.asarray(nuisance_jacobian, dtype=float)
    basis = np.asarray(task_basis, dtype=float)
    if action.ndim != 2 or nuisance.ndim != 2 or action.shape[0] != nuisance.shape[0]:
        raise ValueError("action and nuisance Jacobians must share residual rows")
    if action.shape[1] != basis.shape[0]:
        raise ValueError("task basis is incompatible with action Jacobian")
    estimator = (np.linalg.pinv(nuisance) if estimator_operator is None
                 else np.asarray(estimator_operator, dtype=float))
    expected_shape = (nuisance.shape[1], nuisance.shape[0])
    if estimator.shape != expected_shape:
        raise ValueError(f"estimator_operator must have shape {expected_shape}")
    raw = action @ basis
    residual = (action - nuisance @ estimator @ action) @ basis
    denominator = max(float(np.linalg.svd(raw, compute_uv=False)[0]), np.finfo(float).eps)
    return float(np.linalg.svd(residual, compute_uv=False)[-1] / denominator)


def least_squares_surviving_operator(action_jacobian, nuisance_jacobian, task_basis):
    """Return the task operator surviving minimum-norm linear nuisance fitting.

    For ``r = J theta + B beta`` and minimum-norm least squares over ``beta``,
    this is ``(I - B B^+) J U``. Restricting the column space of ``B`` can only
    increase the residual norm of every fixed task direction, although it may
    also leave more true nuisance uncorrected.
    """
    action = np.asarray(action_jacobian, dtype=float)
    nuisance = np.asarray(nuisance_jacobian, dtype=float)
    basis = np.asarray(task_basis, dtype=float)
    if action.ndim != 2 or nuisance.ndim != 2 or action.shape[0] != nuisance.shape[0]:
        raise ValueError("action and nuisance Jacobians must share residual rows")
    if basis.ndim != 2 or action.shape[1] != basis.shape[0] or basis.shape[1] == 0:
        raise ValueError("task basis is incompatible or empty")
    projector = np.eye(action.shape[0]) - nuisance @ np.linalg.pinv(nuisance)
    return projector @ action @ basis


def estimate_blackbox_mid(residual_function, theta, steps, task_basis=None,
                          switch_tolerance=0.25):
    """Estimate ``M_id`` from a black-box, nuisance-refitted residual function.

    ``residual_function(theta)`` must return the same held-out residual vector after
    the pipeline has rerun its unchanged internal nuisance estimator. ``steps`` are
    coordinate-wise perturbations in native units. A practical starting point is
    0.1--1% of each task tolerance, followed by this built-in half-step check.
    Large disagreement between central differences at ``h`` and ``h/2`` warns of
    correspondence switches, local-minimum changes, or a step outside the linear
    regime; it is not evidence of identifiability.
    """
    theta = np.asarray(theta, dtype=float)
    steps = np.asarray(steps, dtype=float)
    if theta.ndim != 1 or steps.shape != theta.shape or len(theta) == 0:
        raise ValueError("theta and steps must be nonempty vectors with equal shape")
    if not np.isfinite(theta).all() or not np.isfinite(steps).all() or (steps <= 0).any():
        raise ValueError("theta must be finite and every step must be finite and positive")
    if not np.isfinite(switch_tolerance) or switch_tolerance < 0:
        raise ValueError("switch_tolerance must be finite and nonnegative")

    baseline = np.asarray(residual_function(theta.copy()), dtype=float).reshape(-1)
    if len(baseline) == 0 or not np.isfinite(baseline).all():
        raise ValueError("residual_function must return a nonempty finite vector")

    coarse = np.empty((len(baseline), len(theta)), dtype=float)
    fine = np.empty_like(coarse)
    evaluations = 1
    for column, step in enumerate(steps):
        direction = np.zeros_like(theta)
        direction[column] = step
        plus = np.asarray(residual_function(theta + direction), dtype=float).reshape(-1)
        minus = np.asarray(residual_function(theta - direction), dtype=float).reshape(-1)
        half_plus = np.asarray(residual_function(theta + 0.5 * direction), dtype=float).reshape(-1)
        half_minus = np.asarray(residual_function(theta - 0.5 * direction), dtype=float).reshape(-1)
        evaluations += 4
        if any(value.shape != baseline.shape for value in (plus, minus, half_plus, half_minus)):
            raise ValueError("residual dimension changed under perturbation")
        if not all(np.isfinite(value).all() for value in (plus, minus, half_plus, half_minus)):
            raise ValueError("residual_function returned a non-finite perturbation")
        coarse[:, column] = (plus - minus) / (2.0 * step)
        fine[:, column] = (half_plus - half_minus) / step

    denominator = np.maximum(np.linalg.norm(fine, axis=0), np.finfo(float).eps)
    disagreement = np.linalg.norm(fine - coarse, axis=0) / denominator
    basis = np.eye(len(theta)) if task_basis is None else np.asarray(task_basis, dtype=float)
    if basis.ndim != 2 or basis.shape[0] != len(theta) or basis.shape[1] == 0:
        raise ValueError("task_basis must have shape (len(theta), nonzero task dimension)")
    return FiniteDifferenceAudit(
        operator=fine,
        projected_operator=fine @ basis,
        relative_step_disagreement=disagreement,
        steps=steps.copy(),
        stable=bool(np.all(disagreement <= switch_tolerance)),
        evaluations=evaluations,
    )


def gauge_ratio(error_bound, task_margin, lipschitz=1.0):
    error_bound, task_margin, lipschitz = map(float, (error_bound, task_margin, lipschitz))
    if error_bound < 0 or task_margin <= 0 or lipschitz <= 0:
        raise ValueError("gauge inputs must have error>=0, margin>0, and lipschitz>0")
    return 2.0 * lipschitz * error_bound / task_margin


def signal_ratio(operator, task_basis, null_scale):
    null_scale = float(null_scale)
    if not np.isfinite(null_scale) or null_scale <= 0:
        raise ValueError("null_scale must be finite and positive")
    return smallest_gain(operator, task_basis) / null_scale


def predict_boundary(diagnostics):
    if not isinstance(diagnostics, BoundaryDiagnostics):
        raise TypeError("diagnostics must be BoundaryDiagnostics")
    if diagnostics.exact_same_coset or diagnostics.identifiability_gain <= RANK_TOLERANCE:
        return BoundaryPrediction(BoundaryRegime.IDENTIFIABILITY_FAIL, diagnostics,
                                  "same_coset_or_zero_projected_rank")
    if diagnostics.gauge_ratio >= 1.0:
        return BoundaryPrediction(BoundaryRegime.ABSTAIN_GAUGE, diagnostics,
                                  "transport_error_exceeds_robust_margin")
    if diagnostics.observation_ratio < RESOLUTION_THRESHOLD:
        return BoundaryPrediction(BoundaryRegime.ABSTAIN_OBSERVATION, diagnostics,
                                  "task_direction_below_observation_resolution")
    if diagnostics.simple_ratio >= RESOLUTION_THRESHOLD:
        return BoundaryPrediction(BoundaryRegime.SIMPLE_SUFFICIENT, diagnostics,
                                  "simple_statistic_clears_resolution")
    if diagnostics.dense_ratio >= RESOLUTION_THRESHOLD:
        return BoundaryPrediction(BoundaryRegime.DENSE_POTENTIAL, diagnostics,
                                  "dense_clears_resolution_where_simple_does_not")
    return BoundaryPrediction(BoundaryRegime.BELOW_RESOLUTION, diagnostics,
                              "no_declared_reading_clears_resolution")
