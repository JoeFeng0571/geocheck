import numpy as np

from run_tyol_replication import frozen_scores, moment_distance, normalized_moment, published_weld
from analyze_tyol_replication import direction_summary
from run_dexycb_boundary import rotation_axis, transform


def test_centered_moments_ignore_translation():
    points = np.random.RandomState(4).normal(size=(50, 3))
    for order in (2, 3, 4):
        assert np.allclose(normalized_moment(points, order),
                           normalized_moment(points + [4, -2, 7], order))


def test_rotation_leaves_centroid_score_tied_but_changes_anisotropic_moments():
    points = np.random.RandomState(5).normal(size=(200, 3)) * [3, 1, .2]
    center = points.mean(axis=0)
    rotation = rotation_axis(np.array([1., 0., 0.]), np.deg2rad(20))
    delta = transform(rotation, center - rotation @ center)
    opposed = (rotation @ points.T).T + delta[:3, 3]
    scores = frozen_scores(points, points)
    wrong = frozen_scores(opposed, points)
    assert np.isclose(scores["centroid"], wrong["centroid"], atol=1e-12)
    assert wrong["moment234"] > scores["moment234"]


def test_moment_distance_is_zero_on_identical_cloud():
    points = np.random.RandomState(6).normal(size=(80, 3))
    assert moment_distance(points, points, 3) == 0.0
    assert moment_distance(points, points, 4) == 0.0


def test_identity_weld_without_published_camera_pose():
    camera = {"cam_K": [1, 0, 0, 0, 1, 0, 0, 0, 1], "depth_scale": 1}
    assert np.array_equal(published_weld(camera, camera), np.eye(4))


def test_direction_summary_excludes_zeros_from_denominator():
    result = direction_summary([0.1, 0.0, -0.2, 0.3])
    assert result["positive"] == 2
    assert result["zero"] == 1
    assert result["negative"] == 1
    assert np.isclose(result["positive_fraction_nonzero"], 2 / 3)
