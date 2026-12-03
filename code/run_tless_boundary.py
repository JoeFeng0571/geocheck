"""Frozen external real-RGBD boundary experiment on T-LESS BOP19."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from run_dexycb_boundary import (apply_transform, covariance, dense_score, directed_score,
                                 method_scores, quotient_refit_residual, rotation_axis,
                                 stable_hash, stable_seed, transform)


PAIR_QUANTILES = (0.20, 0.40, 0.60, 0.80)
DEPTH_RANGE = (0.10, 2.00)
TARGET_MIN_POINTS = 200
BACKGROUND_MIN_POINTS = 2000
TARGET_CAPS = (300, 600)
BACKGROUND_CAP = 8000
BACKGROUND_RESIDUAL_MAX = 0.02
TRANSLATION = 0.04
ROTATION = np.deg2rad(20.0)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def matrix_from_bop(rotation, translation_mm):
    return transform(np.asarray(rotation, float).reshape(3, 3),
                     np.asarray(translation_mm, float) / 1000.0)


def camera_matrix(camera):
    rotation = np.asarray(camera["cam_R_w2c"], float).reshape(3, 3)
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-3)):
        raise ValueError("invalid published camera rotation")
    return transform(rotation, np.asarray(camera["cam_t_w2c"], float) / 1000.0)


def read_png(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)


def backproject(depth_raw, mask, camera, seed, cap, minimum):
    depth = np.asarray(depth_raw, float) * float(camera["depth_scale"]) / 1000.0
    mask = np.asarray(mask, bool)
    if depth.shape != mask.shape:
        raise ValueError("depth and mask shape mismatch")
    valid = mask & np.isfinite(depth) & (depth >= DEPTH_RANGE[0]) & (depth <= DEPTH_RANGE[1])
    y, x = np.nonzero(valid)
    raw_count = len(x)
    if raw_count < minimum:
        return None
    intrinsic = np.asarray(camera["cam_K"], float).reshape(3, 3)
    z = depth[y, x]
    points = np.column_stack(((x - intrinsic[0, 2]) * z / intrinsic[0, 0],
                              (y - intrinsic[1, 2]) * z / intrinsic[1, 1], z))
    if len(points) > cap:
        index = np.random.RandomState(seed).choice(len(points), cap, replace=False)
        points = points[np.sort(index)]
    return points, int(raw_count)


def fixed_pairs(image_ids):
    image_ids = sorted(map(int, image_ids))
    if len(image_ids) < 2:
        return []
    pairs = []
    for quantile in PAIR_QUANTILES:
        index = min(int(np.floor(quantile * (len(image_ids) - 1))), len(image_ids) - 2)
        pair = (image_ids[index], image_ids[index + 1])
        if pair not in pairs:
            pairs.append(pair)
    return pairs


def world_pose(camera, gt):
    return np.linalg.inv(camera_matrix(camera)) @ matrix_from_bop(
        gt["cam_R_m2c"], gt["cam_t_m2c"])


def associate_target(frame0, frame1, camera0, camera1, info0, info1):
    choices = []
    for index0, gt0 in enumerate(frame0):
        candidates = [(index1, gt1) for index1, gt1 in enumerate(frame1)
                      if int(gt1["obj_id"]) == int(gt0["obj_id"])]
        if not candidates:
            continue
        pose0 = world_pose(camera0, gt0)
        index1, gt1 = min(candidates, key=lambda item: np.linalg.norm(
            world_pose(camera1, item[1])[:3, 3] - pose0[:3, 3]))
        support = min(int(info0[index0]["px_count_visib"]),
                      int(info1[index1]["px_count_visib"]))
        choices.append((support, -int(gt0["obj_id"]), -index0, index0, index1))
    if not choices:
        raise ValueError("no common object instance")
    _, _, _, index0, index1 = max(choices)
    return index0, index1


def load_model_vertices(path):
    """Read vertices through trimesh lazily; the official archive is the sole model source."""
    import trimesh
    mesh = trimesh.load(path, process=False)
    vertices = np.asarray(mesh.vertices, float) / 1000.0
    if len(vertices) > 10000:
        vertices = vertices[np.linspace(0, len(vertices) - 1, 10000).astype(int)]
    return vertices


def shape_equivalent(model_vertices, true_pose, wrong_delta, threshold=0.001):
    true_points = apply_transform(true_pose, model_vertices)
    wrong_points = apply_transform(wrong_delta, true_points)
    forward = cKDTree(true_points).query(wrong_points, k=1)[0]
    backward = cKDTree(wrong_points).query(true_points, k=1)[0]
    return max(float(forward.max()), float(backward.max())) < threshold


def candidate_deltas(center):
    output = []
    for axis_index, axis_name in enumerate("xyz"):
        for sign in (-1, 1):
            delta = np.zeros(3)
            delta[axis_index] = sign * TRANSLATION
            output.append((f"t{axis_name}{sign:+d}", "translation", transform(translation=delta)))
    for axis_index, axis_name in enumerate("xy"):
        axis = np.eye(3)[axis_index]
        for sign in (-1, 1):
            rotation = rotation_axis(axis, sign * ROTATION)
            delta = transform(rotation, center - rotation @ center)
            output.append((f"r{axis_name}{sign:+d}", "rotation", delta))
    return output


def target_mask(scene, image_id, gt_index):
    return read_png(scene / "mask_visib" / f"{image_id:06d}_{gt_index:06d}.png") > 0


def process_pair(root, scene_id, first, second, metadata, model_cache):
    scene = root / "test_primesense" / f"{scene_id:06d}"
    cameras, ground_truth, information = metadata
    camera0, camera1 = cameras[str(first)], cameras[str(second)]
    gt0, gt1 = ground_truth[str(first)], ground_truth[str(second)]
    info0, info1 = information[str(first)], information[str(second)]
    index0, index1 = associate_target(gt0, gt1, camera0, camera1, info0, info1)
    object_id = int(gt0[index0]["obj_id"])
    mask0, mask1 = target_mask(scene, first, index0), target_mask(scene, second, index1)
    depth0 = read_png(scene / "depth" / f"{first:06d}.png")
    depth1 = read_png(scene / "depth" / f"{second:06d}.png")
    weld = camera_matrix(camera1) @ np.linalg.inv(camera_matrix(camera0))

    backgrounds = []
    for image_id, depth, mask, camera in ((first, depth0, mask0, camera0),
                                           (second, depth1, mask1, camera1)):
        loaded = backproject(depth, ~mask, camera,
                             stable_seed("tless-background", scene_id, image_id),
                             BACKGROUND_CAP, BACKGROUND_MIN_POINTS)
        if loaded is None:
            raise ValueError("insufficient background support")
        backgrounds.append(loaded)
    background_residual = dense_score(apply_transform(weld, backgrounds[0][0]), backgrounds[1][0])
    record = {"pair": [first, second], "object_id": object_id,
              "gt_indices": [index0, index1],
              "background_raw_counts": [backgrounds[0][1], backgrounds[1][1]],
              "background_residual": background_residual,
              "qualified": bool(background_residual <= BACKGROUND_RESIDUAL_MAX),
              "rows": [], "excluded_candidates": []}
    if not record["qualified"]:
        record["reason"] = "background_weld_residual"
        return record

    clouds = {}
    raw_counts = None
    for cap in TARGET_CAPS:
        pair = []
        for image_id, depth, mask, camera in ((first, depth0, mask0, camera0),
                                               (second, depth1, mask1, camera1)):
            loaded = backproject(depth, mask, camera,
                                 stable_seed("tless-target", scene_id, image_id, object_id, cap),
                                 cap, TARGET_MIN_POINTS)
            if loaded is None:
                pair = []
                break
            pair.append(loaded)
        if pair:
            clouds[cap] = [item[0] for item in pair]
            if cap == 600:
                raw_counts = [item[1] for item in pair]
    if 600 not in clouds:
        record["qualified"] = False
        record["reason"] = "insufficient_target_support"
        return record
    record["target_raw_counts"] = raw_counts

    true_predictions = {cap: apply_transform(weld, pair[0]) for cap, pair in clouds.items()}
    center = true_predictions[600].mean(0)
    true_model_pose = matrix_from_bop(gt1[index1]["cam_R_m2c"], gt1[index1]["cam_t_m2c"])
    if object_id not in model_cache:
        model_cache[object_id] = load_model_vertices(
            root / "models_eval" / f"obj_{object_id:06d}.ply")
    refit = quotient_refit_residual(*clouds[600])
    candidates = sorted(candidate_deltas(center),
                        key=lambda item: stable_hash("tless-candidate", scene_id, first, item[0]))
    for name, task, delta in candidates:
        if task == "rotation" and shape_equivalent(
                model_cache[object_id], true_model_pose, delta):
            record["excluded_candidates"].append(
                {"candidate": name, "reason": "model_surface_equivalent_below_1mm"})
            continue
        row = {"sequence": f"{scene_id:06d}", "scene_id": scene_id,
               "pair": [first, second], "object_id": object_id,
               "candidate": name, "task": task, "scores": {}}
        for cap, pair in clouds.items():
            observed = pair[1]
            true_predicted = true_predictions[cap]
            wrong_predicted = apply_transform(delta, true_predicted)
            true_scores = method_scores(true_predicted, observed)
            wrong_scores = method_scores(wrong_predicted, observed)
            for method in ("centroid", "covariance", "dense", "directed"):
                row["scores"][f"{method}_{cap}"] = {
                    "reference": true_scores[method], "opposed": wrong_scores[method]}
        key = "centroid_600" if task == "translation" else "covariance_600"
        row["scores"]["task_heuristic"] = dict(row["scores"][key])
        row["scores"]["candidate_refit"] = {"reference": refit, "opposed": refit}
        record["rows"].append(row)
    return record


def run(root):
    base = root / "tless"
    targets = json.loads((base / "test_targets_bop19.json").read_text(encoding="utf-8"))
    scene_ids = sorted({int(item["scene_id"]) for item in targets})
    model_cache, scenes = {}, []
    for scene_id in scene_ids:
        scene = root / "test_primesense" / f"{scene_id:06d}"
        metadata = tuple(json.loads((scene / name).read_text(encoding="utf-8")) for name in
                         ("scene_camera.json", "scene_gt.json", "scene_gt_info.json"))
        pairs = fixed_pairs(metadata[0].keys())
        records = []
        for first, second in pairs:
            try:
                records.append(process_pair(root, scene_id, first, second, metadata, model_cache))
            except (OSError, ValueError, KeyError, IndexError) as error:
                records.append({"pair": [first, second], "qualified": False,
                                "reason": f"qualification_error:{type(error).__name__}", "rows": []})
        rows = [row for record in records for row in record["rows"]]
        scenes.append({"scene_id": scene_id, "sequence": f"{scene_id:06d}", "pairs": records,
                       "qualified": bool(rows), "rows": rows})
    rows = [row for scene in scenes for row in scene["rows"]]
    repo = Path(__file__).resolve().parents[1]
    return {"schema": "tless_external_boundary_v1", "scene_count": len(scenes),
            "qualified_scene_count": sum(scene["qualified"] for scene in scenes),
            "protocol_sha256": sha256(repo / "PREREG_TLESS_EXTERNAL_BOUNDARY_20260720.md"),
            "amendment_sha256": sha256(repo / "PREREG_TLESS_AMENDMENT_1_20260720.md"),
            "runner_sha256": sha256(Path(__file__)), "outcome_fields_read": False,
            "scenes": scenes, "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"scenes": result["scene_count"],
                      "qualified_scenes": result["qualified_scene_count"],
                      "comparisons": len(result["rows"])}, indent=2))


if __name__ == "__main__":
    main()
