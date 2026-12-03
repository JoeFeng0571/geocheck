import numpy as np

import analyze_tless_boundary as analysis
from run_tless_boundary import (associate_target, camera_matrix, candidate_deltas, fixed_pairs,
                                matrix_from_bop)


def camera(angle=0.0):
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.array(((cosine, -sine, 0), (sine, cosine, 0), (0, 0, 1.0)))
    return {"cam_R_w2c": rotation.ravel().tolist(), "cam_t_w2c": [0, 0, 800],
            "cam_K": [500, 0, 320, 0, 500, 240, 0, 0, 1], "depth_scale": 0.1}


def gt(object_id, x):
    return {"obj_id": object_id, "cam_R_m2c": np.eye(3).ravel().tolist(),
            "cam_t_m2c": [x, 0, 700]}


def test_fixed_pairs_are_unique_adjacent_and_quantile_frozen():
    pairs = fixed_pairs([1, 5, 9, 13, 17, 21, 25, 29, 33, 37])
    assert pairs == [(5, 9), (13, 17), (21, 25), (29, 33)]


def test_published_camera_weld_maps_world_consistently():
    first, second = camera(0.1), camera(-0.2)
    weld = camera_matrix(second) @ np.linalg.inv(camera_matrix(first))
    world = np.array([[0.05, -0.02, 0.1]])
    assert np.allclose(
        (world @ camera_matrix(first)[:3, :3].T + camera_matrix(first)[:3, 3])
        @ weld[:3, :3].T + weld[:3, 3],
        world @ camera_matrix(second)[:3, :3].T + camera_matrix(second)[:3, 3])


def test_instance_association_uses_world_pose_and_visibility():
    c0, c1 = camera(0.0), camera(0.2)
    frame0 = [gt(1, 0), gt(1, 100), gt(2, 20)]
    # Construct frame-1 camera poses from the same world poses by direct camera transform.
    frame1 = []
    for item in frame0:
        pose_world = np.linalg.inv(camera_matrix(c0)) @ matrix_from_bop(
            item["cam_R_m2c"], item["cam_t_m2c"])
        pose1 = camera_matrix(c1) @ pose_world
        frame1.append({"obj_id": item["obj_id"], "cam_R_m2c": pose1[:3, :3].ravel().tolist(),
                       "cam_t_m2c": (pose1[:3, 3] * 1000).tolist()})
    info0 = [{"px_count_visib": 500}, {"px_count_visib": 900}, {"px_count_visib": 700}]
    info1 = [{"px_count_visib": 500}, {"px_count_visib": 850}, {"px_count_visib": 700}]
    assert associate_target(frame0, frame1, c0, c1, info0, info1) == (1, 1)


def test_candidate_set_has_six_translations_and_four_rotations():
    candidates = candidate_deltas(np.array([0.1, 0.2, 0.7]))
    assert len(candidates) == 10
    assert sum(task == "translation" for _, task, _ in candidates) == 6
    assert sum(task == "rotation" for _, task, _ in candidates) == 4


def test_tless_analysis_uses_scene_clusters_and_scene_object_groups(monkeypatch):
    monkeypatch.setattr(analysis.common, "REPEATS", 200)
    monkeypatch.setattr(analysis, "sha256", lambda path: "frozen")
    rows, scenes = [], []
    for scene_id in range(1, 21):
        object_id = 1 + scene_id % 4
        scene_rows = []
        for task in ("translation", "rotation"):
            scores = {
                "candidate_refit": {"reference": 1.0, "opposed": 1.0},
                "dense_600": {"reference": 0.0, "opposed": 1.0},
                "dense_300": {"reference": 0.0, "opposed": 1.0},
                "directed_600": {"reference": 0.0, "opposed": 1.0},
                "centroid_600": ({"reference": 0.0, "opposed": 1.0} if task == "translation"
                                 else {"reference": 1.0, "opposed": 1.0}),
                "covariance_600": ({"reference": 1.0, "opposed": 1.0} if task == "rotation"
                                   else {"reference": 0.0, "opposed": 1.0}),
            }
            scores["task_heuristic"] = dict(
                scores["centroid_600" if task == "translation" else "covariance_600"])
            scene_rows.append({"sequence": f"{scene_id:06d}", "scene_id": scene_id,
                               "object_id": object_id, "task": task, "scores": scores})
        rows.extend(scene_rows)
        scenes.append({"scene_id": scene_id, "pairs": [{"qualified": True,
                                                          "background_residual": 0.001}],
                       "rows": scene_rows})
    result = analysis.analyze({"schema": "tless_external_boundary_v1", "scene_count": 20,
                               "qualified_scene_count": 20, "outcome_fields_read": False,
                               "protocol_sha256": "frozen", "amendment_sha256": "frozen",
                               "runner_sha256": "frozen", "scenes": scenes, "rows": rows})
    assert result["mechanism_overall"]
    assert result["dense_positive_method_gate"]
    assert len(result["object_direction"]["eligible_objects"]) == 4
