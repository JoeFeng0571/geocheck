import unittest

import numpy as np

from autodl_v3_freespace_gate import freespace_violation, project
from autodl_v3_freespace_pi3 import (
    apply_similarity,
    freespace_violation_pi3,
    inverse_similarity,
    umeyama,
)
from autodl_v3_pi3_camera_probe import fit_pixel_map
from analyze_v3_selfcam_conformal import tail_probability
from analyze_v3_availability import conformal_lower_threshold


class FreeSpaceTests(unittest.TestCase):
    def setUp(self):
        self.intrinsics = np.array([[100.0, 0.0, 2.0], [0.0, 100.0, 2.0], [0.0, 0.0, 1.0]])
        self.extrinsics = np.eye(4)[None]
        self.observed = np.full((1, 5, 5, 3), np.nan)
        self.observed[0, 2, 2] = [0.0, 0.0, -2.0]

    def test_projection_uses_opengl_forward_depth(self):
        u, v, depth = project(
            np.array([[0.0, 0.0, -2.0]]), self.extrinsics[0], self.intrinsics)
        self.assertAlmostEqual(u[0], 2.0)
        self.assertAlmostEqual(v[0], 2.0)
        self.assertAlmostEqual(depth[0], 2.0)

    def test_predicted_matter_in_observed_free_space_is_penalized(self):
        score = freespace_violation(
            np.array([[0.0, 0.0, -1.0]]), self.observed, self.extrinsics,
            self.intrinsics, scene_scale=1.0, tolerance_fraction=0.0)
        self.assertAlmostEqual(score, 1.0)

    def test_matching_or_occluded_predictions_are_not_penalized(self):
        matching = freespace_violation(
            np.array([[0.0, 0.0, -2.0]]), self.observed, self.extrinsics,
            self.intrinsics, scene_scale=1.0, tolerance_fraction=0.0)
        behind = freespace_violation(
            np.array([[0.0, 0.0, -3.0]]), self.observed, self.extrinsics,
            self.intrinsics, scene_scale=1.0, tolerance_fraction=0.0)
        self.assertAlmostEqual(matching, 0.0)
        self.assertAlmostEqual(behind, 0.0)

    def test_similarity_weld_recovers_known_frame_change(self):
        rng = np.random.RandomState(9)
        source = rng.normal(size=(120, 3))
        angle = 0.4
        rotation = np.array([
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ])
        target = apply_similarity(1.7, rotation, np.array([0.4, -0.2, 0.1]), source)
        estimate = umeyama(source, target)
        recovered = apply_similarity(*estimate, source)
        self.assertLess(np.max(np.linalg.norm(recovered - target, axis=1)), 1e-10)

    def test_pixel_map_is_fit_on_held_out_rays(self):
        yy, xx = np.mgrid[:20, :30]
        z = 1.0 + 0.01 * xx
        local = np.stack([(xx - 14.0) / 80.0 * z, (yy - 9.0) / 90.0 * z, z], axis=-1)
        _, stats = fit_pixel_map(local, seed=3)
        self.assertLess(stats["p95_px"], 1e-10)

    def test_inverse_similarity_round_trip(self):
        rng = np.random.RandomState(11)
        joint = rng.normal(size=(20, 3))
        angle = -0.3
        rotation = np.array([
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ])
        transform = (2.3, rotation, np.array([-0.2, 0.7, 1.1]))
        world = apply_similarity(*transform, joint)
        recovered = inverse_similarity(*transform, world)
        self.assertLess(np.max(np.linalg.norm(recovered - joint, axis=1)), 1e-12)

    def test_pi3_camera_freespace_matches_one_sided_depth_rule(self):
        local = np.full((1, 5, 5, 3), np.nan)
        local[0, 2, 2] = [0.0, 0.0, 2.0]
        mapping = np.array([[100.0, 0.0], [0.0, 100.0], [2.0, 2.0]])
        score = freespace_violation_pi3(
            np.array([[0.0, 0.0, 1.0]]), local, np.eye(4)[None], [mapping],
            (1.0, np.eye(3), np.zeros(3)), scene_scale=1.0,
            tolerance_fraction=0.0)
        matching = freespace_violation_pi3(
            np.array([[0.0, 0.0, 2.0]]), local, np.eye(4)[None], [mapping],
            (1.0, np.eye(3), np.zeros(3)), scene_scale=1.0,
            tolerance_fraction=0.0)
        behind = freespace_violation_pi3(
            np.array([[0.0, 0.0, 3.0]]), local, np.eye(4)[None], [mapping],
            (1.0, np.eye(3), np.zeros(3)), scene_scale=1.0,
            tolerance_fraction=0.0)
        self.assertAlmostEqual(score, 1.0)
        self.assertAlmostEqual(matching, 0.0)
        self.assertAlmostEqual(behind, 0.0)

    def test_pi3_camera_reports_occlusion_as_missing_evidence(self):
        local = np.full((1, 5, 5, 3), np.nan)
        local[0, 2, 2] = [0.0, 0.0, 2.0]
        mapping = np.array([[100.0, 0.0], [0.0, 100.0], [2.0, 2.0]])
        _, front = freespace_violation_pi3(
            np.array([[0.0, 0.0, 1.0]]), local, np.eye(4)[None], [mapping],
            (1.0, np.eye(3), np.zeros(3)), 1.0, tolerance_fraction=0.0,
            return_diagnostics=True)
        _, behind = freespace_violation_pi3(
            np.array([[0.0, 0.0, 3.0]]), local, np.eye(4)[None], [mapping],
            (1.0, np.eye(3), np.zeros(3)), 1.0, tolerance_fraction=0.0,
            return_diagnostics=True)
        self.assertEqual(front["violating_fraction"], 1.0)
        self.assertEqual(front["testable_fraction"], 1.0)
        self.assertEqual(front["occluded_fraction"], 0.0)
        self.assertEqual(behind["violating_fraction"], 0.0)
        self.assertEqual(behind["testable_fraction"], 0.0)
        self.assertEqual(behind["occluded_fraction"], 1.0)

    def test_tail_probability_is_smoothed_and_monotone(self):
        result = tail_probability([1.0, 2.0, 3.0], [0.0, 2.0, 4.0])
        np.testing.assert_allclose(result, [1.0, 0.75, 0.25])

    def test_availability_threshold_is_lower_tail(self):
        threshold = conformal_lower_threshold(np.arange(1.0, 20.0), alpha=0.1)
        self.assertEqual(threshold, 2.0)


if __name__ == "__main__":
    unittest.main()
