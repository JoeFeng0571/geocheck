import numpy as np

from offtheshelf_refit_audit import blackbox_mid_audit, box_surface, dense_score, run, yaw


def test_centered_yaw_is_an_exact_centroid_tie_but_not_a_dense_tie():
    rng = np.random.default_rng(3)
    points = rng.normal(size=(200, 3))
    rotated = yaw(points, 8.0)
    assert np.linalg.norm(points.mean(0) - rotated.mean(0)) < 1e-12
    assert dense_score(points, rotated) > 0


def test_offtheshelf_full_refit_flattens_more_than_restricted_and_frozen():
    result = run(seed=20260721, include_mid=False)
    score_range = result["score_range"]
    assert score_range["full"] < score_range["translation_only"]
    assert score_range["full"] < score_range["frozen"]
    assert result["ranking_accuracy"]["full"] == 0.5
    assert result["ranking_accuracy"]["translation_only"] == 1.0
    assert result["ranking_accuracy"]["frozen"] == 1.0


def test_blackbox_mid_breaks_when_rotation_is_not_refit():
    rng = np.random.default_rng(20260721)
    source = box_surface(rng, points_per_face=30)
    observed = source + rng.normal(scale=0.0005, size=source.shape)
    result = blackbox_mid_audit(source, observed)
    full = result["full"]
    restricted = result["translation_only"]
    assert restricted["stable"]
    assert restricted["smallest_gain_per_degree"] > 20 * full["smallest_gain_per_degree"]
