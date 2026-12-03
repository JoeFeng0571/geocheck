import unittest

import numpy as np
import torch

from autodl_v3_freespace_pi3 import apply_similarity
from autodl_v3_freespace_real import (
    boxes_to_mask,
    fit_deployable_weld,
    fit_dominant_plane,
    parse_containment,
    parse_support,
    postprocess_detections,
    points_in_box,
    select_background_support,
    support_candidate,
    support_relation_features,
)
from analyze_v3_deployable_real import cross_calibrate, metric_summary, session_folds
from analyze_v3_strong_heuristic import average_precision


class DeployableRealTests(unittest.TestCase):
    def test_containment_parser_has_frozen_single_object_scope(self):
        self.assertEqual(
            parse_containment("pick up the marker and place it in the cup"),
            ("marker", "cup"))
        self.assertEqual(
            parse_containment("put the red block into the pot"),
            ("red block", "pot"))
        self.assertIsNone(parse_containment("put both the carrot and the ball in the bowl"))
        self.assertIsNone(parse_containment("put blue cup on plate"))

    def test_support_parser_is_a_frozen_task_whitelist(self):
        self.assertEqual(parse_support("put blue cup on plate"), ("blue cup", "plate"))
        self.assertEqual(
            parse_support("pick up the knife and put it on the plate"),
            ("knife", "plate"))
        self.assertIsNone(parse_support("put the lid on the table"))

    def test_box_mask_maps_and_expands_coordinates(self):
        mask = boxes_to_mask([[25, 20, 75, 80]], (100, 100), (10, 10), expansion=0.0)
        self.assertTrue(mask[2:8, 2:8].all())
        self.assertFalse(mask[:2].any())
        self.assertFalse(mask[:, :2].any())

    def test_background_selection_excludes_movers(self):
        yy, xx = np.mgrid[:40, :50]
        points0 = np.stack([xx, yy, np.ones_like(xx)], axis=-1).astype(float)
        points1 = points0.copy()
        confidence = np.ones((40, 50))
        excluded = np.zeros((40, 50), bool)
        excluded[10:20, 10:20] = True
        support = select_background_support(
            points0, points1, confidence, confidence, excluded,
            quantile=1.0, minimum=100)
        self.assertFalse(support[excluded].any())
        self.assertEqual(int(support.sum()), 1900)

    def test_deployable_weld_recovers_scale_translation_on_heldout_blocks(self):
        yy, xx = np.mgrid[:64, :80]
        source = np.stack([
            (xx - 40) / 30.0,
            (yy - 32) / 25.0,
            1.0 + 0.1 * np.sin(xx / 7.0) + 0.05 * np.cos(yy / 5.0),
        ], axis=-1)
        transform = (1.7, np.eye(3), np.array([0.2, -0.4, 0.3]))
        target = apply_similarity(*transform, source.reshape(-1, 3)).reshape(source.shape)
        support = np.ones(source.shape[:2], bool)
        estimate, diagnostics = fit_deployable_weld(source, target, support, seed=4)
        recovered = apply_similarity(*estimate, source.reshape(-1, 3)).reshape(source.shape)
        self.assertLess(np.max(np.linalg.norm(recovered - target, axis=-1)), 1e-10)
        self.assertEqual(diagnostics["model"], "st4")
        self.assertLess(diagnostics["heldout_residual"], 1e-10)

    def test_support_candidate_places_bottom_on_target_top(self):
        yy, xx = np.mgrid[-10:11, -10:11]
        plane = np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)], axis=1) * 0.01
        _, normal, diagnostics = fit_dominant_plane(plane, scene_scale=1.0, seed=7)
        self.assertLess(diagnostics["plane_residual"], 1e-12)
        source = np.array([[-0.05, 0.0, 0.4], [0.05, 0.0, 0.6]])
        target = np.array([[0.9, 1.0, 0.2], [1.1, 1.0, 0.2]])
        candidate, oriented = support_candidate(source, target, np.zeros(3), normal)
        self.assertGreater(oriented @ np.array([0.0, 0.0, 1.0]), 0.99)
        self.assertAlmostEqual(np.quantile(candidate @ oriented, 0.1),
                               np.quantile(target @ oriented, 0.9))
        np.testing.assert_allclose(
            candidate.mean(0)[:2], target.mean(0)[:2], atol=1e-12)

    def test_support_relation_separates_contact_and_overhang(self):
        target = np.array([
            [-1.0, -1.0, 0.0], [-1.0, 1.0, 0.0],
            [1.0, -1.0, 0.0], [1.0, 1.0, 0.0],
        ])
        supported = np.array([
            [-0.2, -0.2, 0.0], [-0.2, 0.2, 0.0],
            [0.2, -0.2, 0.0], [0.2, 0.2, 0.0],
        ])
        clean = support_relation_features(
            supported, target, np.array([0.0, 0.0, 1.0]), scene_scale=2.0)
        hovering = support_relation_features(
            supported + [0.0, 0.0, 0.4], target,
            np.array([0.0, 0.0, 1.0]), scene_scale=2.0)
        outside = support_relation_features(
            supported + [2.0, 0.0, 0.0], target,
            np.array([0.0, 0.0, 1.0]), scene_scale=2.0)
        self.assertAlmostEqual(clean["contact_gap"], 0.0)
        self.assertAlmostEqual(clean["overhang"], 0.0)
        self.assertGreater(hovering["contact_gap"], 0.0)
        self.assertAlmostEqual(hovering["overhang"], 0.0)
        self.assertAlmostEqual(outside["contact_gap"], 0.0)
        self.assertGreater(outside["overhang"], 0.0)

    def test_box_points_select_highest_confidence_only(self):
        points = np.arange(8 * 10 * 3, dtype=float).reshape(8, 10, 3)
        confidence = np.arange(80, dtype=float).reshape(8, 10)
        selected = points_in_box(
            points, confidence, [0, 0, 10, 8], (8, 10), count=5, minimum=3)
        expected = points.reshape(-1, 3)[-5:][::-1]
        np.testing.assert_array_equal(selected, expected)

    def test_session_folds_are_deterministic_and_balanced(self):
        sessions = [f"session_{index:02d}" for index in range(17)]
        first = session_folds(sessions)
        second = session_folds(reversed(sessions))
        self.assertEqual(first, second)
        counts = [sum(value == fold for value in first.values()) for fold in range(3)]
        self.assertEqual(counts, [6, 6, 5])

    def test_new_owl_api_text_labels_are_normalized(self):
        class Processor:
            def post_process_grounded_object_detection(self, *args, **kwargs):
                return [{"boxes": torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
                         "scores": torch.tensor([0.7]), "text_labels": ["a cup"]}]

        boxes, scores, labels = postprocess_detections(
            Processor(), object(), torch.tensor([[10, 10]]), ["a cup"])
        np.testing.assert_allclose(boxes, [[1, 2, 3, 4]])
        np.testing.assert_allclose(scores, [0.7], rtol=1e-6)
        self.assertEqual(labels, ["a cup"])

    def test_failure_scores_do_not_enter_calibration(self):
        rows = []
        for session in range(6):
            for index in range(12):
                reward = int(index < 6)
                value = 0.01 * (1 + session + index)
                rows.append({
                    "id": (session, index),
                    "session": f"session_{session}",
                    "reward": reward,
                    "scores": {"centroid": value, "surface": value, "free": value},
                })
        baseline, _ = cross_calibrate(rows)
        changed = [
            {**row, "scores": ({key: 1000.0 + value for key, value in row["scores"].items()}
                                if row["reward"] == 0 else row["scores"])}
            for row in rows
        ]
        perturbed, _ = cross_calibrate(changed)
        baseline_success = {row["id"]: row["evidence"] for row in baseline if row["reward"] == 1}
        perturbed_success = {row["id"]: row["evidence"] for row in perturbed if row["reward"] == 1}
        self.assertEqual(baseline_success, perturbed_success)

    def test_real_metric_accepts_unequal_class_sizes(self):
        rows = []
        for reward, count, value in ((1, 3, 0.0), (0, 5, 1.0)):
            for _ in range(count):
                rows.append({"reward": reward,
                             "evidence": {metric: value for metric in
                                          ("centroid", "surface", "free", "combined")}})
        result = metric_summary(rows)
        self.assertEqual(result["combined"]["auroc"], 1.0)

    def test_average_precision_handles_ties_by_threshold(self):
        self.assertAlmostEqual(average_precision([0.0, 0.0], [1.0, 1.0]), 1.0)
        self.assertAlmostEqual(average_precision([0.0], [0.0]), 0.5)


if __name__ == "__main__":
    unittest.main()
