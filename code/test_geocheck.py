import unittest

import numpy as np

from geocheck import (
    CertificateContract,
    CertificateConfig,
    CertificateResult,
    accept_v2,
    apply_T,
    certificate,
    certificate_v2,
    estimate_normals,
    estimate_component_scales,
    fit_certificate_calibration,
    fit_contract_calibration,
    rank_certificate_results,
    split_anchor_heldout,
    weld,
)


def se3(yaw=0.0, translation=(0.0, 0.0, 0.0)):
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = translation
    return T


def in_place_error(T, angle, center):
    error = se3(angle)
    error[:3, 3] = center - error[:3, :3] @ center
    return error @ T


class GeoCheckV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.RandomState(7)
        cls.base = rng.uniform(-1.0, 1.0, (180, 3)) * np.array([0.18, 0.055, 0.035])
        cls.true_action = se3(0.4, (0.24, 0.09, 0.02))
        cls.config = CertificateConfig(cap=180, min_points=30, trim_fraction=0.1)
        null = []
        for seed in range(80):
            noise = np.random.RandomState(seed)
            O0 = cls.base + noise.normal(scale=0.002, size=cls.base.shape)
            O1 = apply_T(cls.true_action, cls.base) + noise.normal(scale=0.002, size=cls.base.shape)
            null.append(certificate_v2(cls.true_action, O0, O1, config=cls.config))
        cls.calibration = fit_certificate_calibration(null, alpha=0.1)

    def test_legacy_certificate_is_unchanged(self):
        O1 = apply_T(self.true_action, self.base)
        direct = certificate(self.true_action, self.base, O1)
        self.assertLess(direct, 1e-12)

    def test_translation_and_rotation_are_separated(self):
        O1 = apply_T(self.true_action, self.base)
        true = certificate_v2(self.true_action, self.base, O1, config=self.config)
        wrong = self.true_action.copy()
        wrong[:3, 3] += [0.06, 0.0, 0.0]
        shifted = certificate_v2(wrong, self.base, O1, config=self.config)
        self.assertGreater(shifted.raw["translation"], 0.05)
        self.assertAlmostEqual(true.raw["rotation"], shifted.raw["rotation"], places=10)

    def test_center_preserving_rotation_has_a_fixed_decision(self):
        O1 = apply_T(self.true_action, self.base)
        center = O1.mean(0)
        wrong_action = in_place_error(self.true_action, np.deg2rad(45.0), center)
        wrong = certificate_v2(
            wrong_action, self.base, O1, calibration=self.calibration, config=self.config)
        self.assertLess(wrong.raw["translation"], 1e-10)
        self.assertLess(wrong.normalized["translation"], 1e-6)
        self.assertGreater(wrong.normalized["rotation"], 1.0)
        self.assertFalse(accept_v2(wrong))

    def test_orientation_contract_ranks_center_preserving_rotation(self):
        O1 = apply_T(self.true_action, self.base)
        center = O1.mean(0)
        wrong_action = in_place_error(self.true_action, np.deg2rad(35.0), center)
        results = {
            "true": certificate_v2(self.true_action, self.base, O1, config=self.config),
            "rotated": certificate_v2(wrong_action, self.base, O1, config=self.config),
        }
        ranking = rank_certificate_results(results, CertificateContract.orientation())
        self.assertFalse(ranking.abstained)
        self.assertEqual(ranking.winner, "true")
        self.assertGreater(ranking.margin, 0.0)

    def test_pose_contract_abstains_on_component_tradeoff(self):
        results = {
            "better_position": CertificateResult(
                raw={"translation": 0.01, "rotation": 0.04}),
            "better_orientation": CertificateResult(
                raw={"translation": 0.04, "rotation": 0.01}),
        }
        ranking = rank_certificate_results(results, CertificateContract.pose())
        self.assertTrue(ranking.abstained)
        self.assertEqual(set(ranking.nondominated), set(results))
        self.assertIn("ambiguous_pareto_front", ranking.reasons)

    def test_scaled_max_contract_requires_independent_scales(self):
        contract = CertificateContract("pose_with_tolerances", ("translation", "rotation"), "max")
        results = {
            "a": CertificateResult(
                raw={"translation": 0.01, "rotation": 0.03},
                nonconformity={"translation": 10.0, "rotation": 10.0}),
            "b": CertificateResult(raw={"translation": 0.02, "rotation": 0.01}),
        }
        with self.assertRaises(ValueError):
            rank_certificate_results(results, contract)
        ranking = rank_certificate_results(
            results, contract, component_scales={"translation": 0.01, "rotation": 0.03})
        self.assertEqual(ranking.winner, "a")
        self.assertAlmostEqual(ranking.normalized["a"]["translation"], 1.0)

    def test_correct_action_passes_calibration(self):
        O1 = apply_T(self.true_action, self.base)
        result = certificate_v2(
            self.true_action, self.base, O1, calibration=self.calibration, config=self.config)
        self.assertTrue(accept_v2(result))
        self.assertLessEqual(result.score, 1.0)

    def test_spatial_split_is_disjoint_and_exhaustive(self):
        anchor, held = split_anchor_heldout(
            self.base, frac=0.5, seed=3, mode="spatial", return_indices=True)
        self.assertGreater(len(anchor), 0)
        self.assertGreater(len(held), 0)
        self.assertEqual(len(np.intersect1d(anchor, held)), 0)
        self.assertEqual(len(np.union1d(anchor, held)), len(self.base))

    def test_low_support_abstains(self):
        result = certificate_v2(
            self.true_action, self.base[:10], apply_T(self.true_action, self.base[:10]),
            config=self.config)
        self.assertTrue(result.abstained)
        self.assertIn("insufficient_object_points", result.reasons)

    def test_coverage_mismatch_abstains_when_requested(self):
        config = CertificateConfig(min_points=10, min_support_ratio=0.8)
        result = certificate_v2(
            self.true_action, self.base,
            apply_T(self.true_action, self.base[:100]), config=config)
        self.assertTrue(result.abstained)
        self.assertIn("support_mismatch", result.reasons)

    def test_insufficient_calibration_abstains_instead_of_accepting(self):
        null = []
        for seed in range(5):
            rng = np.random.RandomState(700 + seed)
            O0 = self.base + rng.normal(scale=0.002, size=self.base.shape)
            O1 = apply_T(self.true_action, self.base) + rng.normal(scale=0.002, size=self.base.shape)
            null.append(certificate_v2(self.true_action, O0, O1, config=self.config))
        calibration = fit_certificate_calibration(null, alpha=0.05)
        self.assertFalse(calibration.valid)
        self.assertIn("insufficient_nulls_for_finite_threshold", calibration.reasons)
        restored = type(calibration).from_dict(calibration.to_dict())
        self.assertFalse(restored.valid)
        self.assertTrue(all(np.isinf(value) for value in restored.thresholds.values()))
        wrong = self.true_action.copy()
        wrong[:3, 3] += [10.0, 0.0, 0.0]
        result = certificate_v2(
            wrong, self.base, apply_T(self.true_action, self.base),
            calibration=calibration, config=self.config)
        self.assertTrue(result.abstained)
        self.assertIn("invalid_calibration", result.reasons)

    def test_calibration_config_mismatch_abstains(self):
        mismatched = CertificateConfig(
            cap=180, min_points=30, trim_fraction=0.1, residual_mode="observation")
        result = certificate_v2(
            self.true_action, self.base, apply_T(self.true_action, self.base),
            calibration=self.calibration, config=mismatched)
        self.assertTrue(result.abstained)
        self.assertIn("calibration_config_mismatch", result.reasons)

    def test_group_calibration_counts_tasks_not_episodes(self):
        nulls, groups = [], []
        for task in range(7):
            for episode in range(10):
                noise = np.random.RandomState(1000 + 10 * task + episode)
                O0 = self.base + noise.normal(scale=0.002, size=self.base.shape)
                O1 = apply_T(self.true_action, self.base) + noise.normal(
                    scale=0.002, size=self.base.shape)
                nulls.append(certificate_v2(self.true_action, O0, O1, config=self.config))
                groups.append(f"task-{task}")
        calibration = fit_contract_calibration(
            nulls, CertificateContract.position(), alpha=0.05,
            groups=groups, provenance="grouped_test")
        self.assertEqual(calibration.n_input, 70)
        self.assertEqual(calibration.n_usable, 70)
        self.assertEqual(calibration.n_groups, 7)
        self.assertEqual(len(calibration.null_scores["translation"]), 7)
        self.assertFalse(calibration.valid)
        self.assertTrue(np.isinf(calibration.thresholds["translation"]))

    def test_group_calibration_boundary_is_nineteen_groups(self):
        nulls, groups = [], []
        for task in range(19):
            noise = np.random.RandomState(1200 + task)
            O0 = self.base + noise.normal(scale=0.002, size=self.base.shape)
            O1 = apply_T(self.true_action, self.base) + noise.normal(
                scale=0.002, size=self.base.shape)
            nulls.append(certificate_v2(self.true_action, O0, O1, config=self.config))
            groups.append(f"task-{task}")
        calibration = fit_certificate_calibration(
            nulls, alpha=0.05, components=("translation",), correction="none",
            groups=groups, provenance="grouped_test")
        self.assertTrue(calibration.valid)
        self.assertEqual(calibration.n_groups, 19)
        self.assertEqual(calibration.group_quantile, 1.0)
        restored = type(calibration).from_dict(calibration.to_dict())
        self.assertEqual(restored.n_groups, 19)
        self.assertEqual(restored.group_quantile, 1.0)
        insufficient = fit_certificate_calibration(
            nulls[:-1], alpha=0.05, components=("translation",), correction="none",
            groups=groups[:-1], provenance="grouped_test")
        self.assertFalse(insufficient.valid)

    def test_required_quality_gates_abstain(self):
        config = CertificateConfig(
            min_points=30, require_weld_quality=True, require_visibility_quality=True)
        result = certificate_v2(
            self.true_action, self.base, apply_T(self.true_action, self.base), config=config)
        self.assertTrue(result.abstained)
        self.assertIn("missing_weld_quality", result.reasons)
        self.assertIn("missing_visibility_quality", result.reasons)

    def test_candidate_independent_correspondence_score(self):
        O1 = apply_T(self.true_action, self.base)
        index = np.arange(len(self.base))
        true = certificate_v2(
            self.true_action, self.base, O1, config=self.config,
            correspondences=(index, index))
        wrong_action = self.true_action.copy()
        wrong_action[:3, 3] += [0.04, 0.0, 0.0]
        wrong = certificate_v2(
            wrong_action, self.base, O1, config=self.config,
            correspondences=(index, index))
        self.assertLess(true.raw["correspondence"], 1e-12)
        self.assertGreater(wrong.raw["correspondence"], 0.039)
        direct = certificate_v2(
            self.true_action, self.base, O1, config=self.config,
            correspondences=(self.base, O1))
        self.assertLess(direct.raw["correspondence"], 1e-12)

    def test_surface_residual_with_fixed_normals(self):
        rng = np.random.RandomState(13)
        direction = rng.normal(size=(160, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        scale = np.array([0.16, 0.08, 0.05])
        O0 = direction * scale
        normals0 = O0 / (scale ** 2)
        normals0 /= np.linalg.norm(normals0, axis=1, keepdims=True)
        O1 = apply_T(self.true_action, O0)
        normals1 = (self.true_action[:3, :3] @ normals0.T).T
        true = certificate_v2(
            self.true_action, O0, O1, config=self.config,
            normals0=normals0, normals1=normals1)
        wrong_action = self.true_action.copy()
        wrong_action[:3, 3] += [0.0, 0.0, 0.03]
        wrong = certificate_v2(
            wrong_action, O0, O1, config=self.config,
            normals0=normals0, normals1=normals1)
        self.assertLess(true.raw["surface"], 1e-12)
        self.assertGreater(wrong.raw["surface"], 0.005)

    def test_surface_residual_is_invariant_to_normal_scale(self):
        rng = np.random.RandomState(17)
        direction = rng.normal(size=(100, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        O1 = apply_T(self.true_action, direction)
        normals1 = (self.true_action[:3, :3] @ direction.T).T
        unit = certificate_v2(
            self.true_action, direction, O1, config=self.config,
            normals0=direction, normals1=normals1)
        scaled = certificate_v2(
            self.true_action, direction, O1, config=self.config,
            normals0=7.0 * direction, normals1=0.2 * normals1)
        self.assertAlmostEqual(unit.raw["surface"], scaled.raw["surface"], places=12)

    def test_reflection_is_not_a_rotation_symmetry(self):
        reflection = np.diag([-1.0, 1.0, 1.0])
        with self.assertRaises(ValueError):
            certificate_v2(
                self.true_action, self.base, apply_T(self.true_action, self.base),
                config=self.config, symmetries=[reflection])

    def test_normal_estimation_shape(self):
        normals = estimate_normals(self.base, k=12)
        self.assertEqual(normals.shape, self.base.shape)
        self.assertTrue(np.allclose(np.linalg.norm(normals, axis=1), 1.0))

    def test_calibration_round_trip(self):
        restored = type(self.calibration).from_dict(self.calibration.to_dict())
        self.assertEqual(restored.thresholds, self.calibration.thresholds)
        self.assertEqual(set(restored.null_scores), set(self.calibration.null_scores))
        self.assertEqual(restored.config_signature, self.calibration.config_signature)
        self.assertEqual(restored.valid, self.calibration.valid)

    def test_candidate_independent_component_scales(self):
        null = []
        for seed in range(6):
            rng = np.random.RandomState(500 + seed)
            O0 = self.base + rng.normal(scale=0.002, size=self.base.shape)
            O1 = apply_T(self.true_action, self.base) + rng.normal(scale=0.002, size=self.base.shape)
            null.append(certificate_v2(self.true_action, O0, O1, config=self.config))
        scales = estimate_component_scales(null)
        result = certificate_v2(
            self.true_action, self.base, apply_T(self.true_action, self.base),
            config=self.config, component_scales=scales)
        for component in scales:
            self.assertAlmostEqual(
                result.nonconformity[component], result.raw[component] / scales[component])

    def test_weld_can_return_diagnostics(self):
        rng = np.random.RandomState(11)
        P0 = rng.uniform(-1.0, 1.0, (120, 3)) * [0.8, 0.7, 0.3]
        forward = se3(0.2, (0.5, -0.2, 0.1))
        P1 = 1.3 * apply_T(forward, P0)
        a, R, t, inliers, diagnostics = weld(P1, P0, return_diagnostics=True)
        recovered = (a * (R @ P1.T)).T + t
        self.assertTrue(diagnostics.valid)
        self.assertEqual(inliers.sum(), len(P0))
        self.assertLess(np.median(np.linalg.norm(recovered - P0, axis=1)), 1e-8)

    def test_weld_rejects_collinear_correspondences(self):
        x = np.linspace(-1.0, 1.0, 20)
        P0 = np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])
        P1 = P0 + [0.5, 0.0, 0.0]
        with self.assertRaises(ValueError):
            weld(P1, P0)


if __name__ == "__main__":
    unittest.main()
