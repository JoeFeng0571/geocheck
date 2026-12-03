import numpy as np

from analyze_route_b_factorial import (auc_lower_reference, baseline_recommendations, class_valid,
                                       paired_accuracy)
from boundary_predictor import predict_boundary
from run_route_b_factorial import (cell_factors, diagnostics_for_cell, refit_score,
                                   simulate_scene)


def test_factorial_has_every_frozen_cell_once():
    cells = list(cell_factors())
    assert len(cells) == 32
    assert len({tuple(cell.items()) for cell in cells}) == 32


def test_every_predictor_class_is_represented():
    regimes = {predict_boundary(diagnostics_for_cell(cell)).regime.value
               for cell in cell_factors()}
    assert regimes == {"IDENTIFIABILITY_FAIL", "ABSTAIN_GAUGE", "ABSTAIN_OBSERVATION",
                       "SIMPLE_SUFFICIENT", "DENSE_POTENTIAL", "BELOW_RESOLUTION"}


def test_exact_refit_is_invariant_to_a_rigid_candidate():
    rng = np.random.RandomState(12)
    source = rng.normal(size=(60, 3))
    target = source + rng.normal(0.0, 0.01, source.shape)
    wrong = source + [0.3, -0.2, 0.1]
    assert abs(refit_score(source, target, 0) - refit_score(wrong, target, 0)) < 1e-12


def test_rotation_centroid_reading_is_an_exact_tie_in_scene_generator():
    factors = {"nuisance": "frozen", "gauge_bound_fraction": 0.1,
               "visibility": "good", "task": "rotation",
               "reconstruction_quality": "good"}
    row = simulate_scene(factors, 0, 123)
    assert abs(row["scores"]["simple"]["reference"]
               - row["scores"]["simple"]["opposed"]) < 1e-12


def test_tie_aware_metrics():
    assert paired_accuracy([1.0, 2.0], [1.0, 3.0]) == 0.75
    assert auc_lower_reference([0.0, 0.0], [1.0, 1.0]) == 1.0


def test_abstention_requires_an_upper_not_lower_accuracy_bound():
    ci = {"dense": {"paired_accuracy": {"ci95": [0.50, 0.75]}}}
    assert not class_valid("ABSTAIN_GAUGE", {}, ci)


def test_below_resolution_requires_upper_auc_bounds():
    ci = {"simple": {"auc": {"ci95": [0.50, 0.69]}},
          "dense": {"auc": {"ci95": [0.50, 0.71]}}}
    assert not class_valid("BELOW_RESOLUTION", {}, ci)


def test_baselines_use_amended_physical_factor_names():
    cell = {"factors": {"task": "rotation", "visibility": "poor",
                        "reconstruction_quality": "good"}}
    assert baseline_recommendations(cell, "abstain") == {
        "task_only": "dense", "visibility_only": "abstain",
        "dense_snr_only": "dense", "majority": "abstain"}
