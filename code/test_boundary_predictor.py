import numpy as np
import pytest

from boundary_predictor import (BoundaryDiagnostics, BoundaryRegime, gauge_ratio,
                                estimate_blackbox_mid, identifiability_gain,
                                least_squares_surviving_operator, predict_boundary,
                                signal_ratio)


def diagnostics(**updates):
    values = dict(identifiability_gain=1.0, gauge_ratio=0.2, observation_ratio=2.0,
                  simple_ratio=2.0, dense_ratio=2.0, exact_same_coset=False)
    values.update(updates)
    return BoundaryDiagnostics(**values)


@pytest.mark.parametrize(("updates", "expected"), [
    ({"exact_same_coset": True}, BoundaryRegime.IDENTIFIABILITY_FAIL),
    ({"identifiability_gain": 0.0}, BoundaryRegime.IDENTIFIABILITY_FAIL),
    ({"gauge_ratio": 1.0}, BoundaryRegime.ABSTAIN_GAUGE),
    ({"observation_ratio": 1.19}, BoundaryRegime.ABSTAIN_OBSERVATION),
    ({}, BoundaryRegime.SIMPLE_SUFFICIENT),
    ({"simple_ratio": 0.0}, BoundaryRegime.DENSE_POTENTIAL),
    ({"simple_ratio": 0.0, "dense_ratio": 1.19}, BoundaryRegime.BELOW_RESOLUTION),
])
def test_frozen_decision_order(updates, expected):
    assert predict_boundary(diagnostics(**updates)).regime == expected


def test_full_same_group_nuisance_has_zero_identifiability_gain():
    rng = np.random.RandomState(4)
    jacobian = rng.normal(size=(30, 6))
    basis = np.eye(6)
    assert identifiability_gain(jacobian, jacobian, basis) < 1e-12


def test_restricted_nuisance_retains_orthogonal_action_direction():
    action = np.eye(3)
    nuisance = np.array([[1.0], [0.0], [0.0]])
    basis = np.array([[0.0], [1.0], [0.0]])
    assert np.isclose(identifiability_gain(action, nuisance, basis), 1.0)


def test_blackbox_mid_recovers_surviving_direction_and_zeroes_refitted_one():
    # The internal nuisance fit cancels theta[0], while theta[1] survives in
    # a two-component held-out residual vector.
    def refitted_residual(theta):
        return np.array([0.0 * theta[0], 2.0 * theta[1]])

    audit = estimate_blackbox_mid(refitted_residual, np.zeros(2), np.array([1e-3, 1e-3]))
    assert np.allclose(audit.operator, np.diag([0.0, 2.0]))
    assert audit.stable
    assert audit.evaluations == 9


def test_blackbox_mid_flags_a_step_that_crosses_a_correspondence_switch():
    def switched_residual(theta):
        return np.array([theta[0] if abs(theta[0]) < 0.075 else 3.0 * theta[0]])

    audit = estimate_blackbox_mid(switched_residual, np.zeros(1), np.array([0.1]))
    assert not audit.stable
    assert audit.relative_step_disagreement[0] > 0.25


def test_restricting_nested_least_squares_nuisance_cannot_reduce_task_norms():
    rng = np.random.default_rng(20260721)
    q, _ = np.linalg.qr(rng.normal(size=(20, 6)))
    small_nuisance, large_nuisance = q[:, :2], q[:, :5]
    action = rng.normal(size=(20, 4))
    basis = np.eye(4)
    restricted = least_squares_surviving_operator(action, small_nuisance, basis)
    full = least_squares_surviving_operator(action, large_nuisance, basis)
    for _ in range(100):
        direction = rng.normal(size=4)
        assert np.linalg.norm(restricted @ direction) + 1e-10 >= np.linalg.norm(full @ direction)


def test_least_squares_full_group_cancels_matching_action_jacobian():
    rng = np.random.default_rng(9)
    action = rng.normal(size=(18, 6))
    surviving = least_squares_surviving_operator(action, action, np.eye(6))
    assert np.linalg.norm(surviving) < 1e-10


def test_gauge_and_signal_ratios_follow_frozen_definitions():
    assert np.isclose(gauge_ratio(0.01, 0.04), 0.5)
    assert np.isclose(signal_ratio(np.diag([2.0, 3.0]), np.eye(2), 1.0), 2.0)


def test_invalid_diagnostics_are_rejected():
    with pytest.raises(ValueError):
        diagnostics(dense_ratio=-1.0)


def test_large_gauge_ratio_means_abstain_not_declared_failure():
    prediction = predict_boundary(diagnostics(gauge_ratio=1.01))
    assert prediction.regime == BoundaryRegime.ABSTAIN_GAUGE
    assert "failure" not in prediction.active_rule
