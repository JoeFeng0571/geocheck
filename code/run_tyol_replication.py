"""Frozen TYO-L real-RGBD replication of the task-moment hierarchy."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from run_tless_boundary import (
    BACKGROUND_CAP,
    BACKGROUND_MIN_POINTS,
    BACKGROUND_RESIDUAL_MAX,
    DEPTH_RANGE,
    ROTATION,
    TARGET_CAPS,
    TARGET_MIN_POINTS,
    TRANSLATION,
    apply_transform,
    backproject,
    camera_matrix,
    candidate_deltas,
    dense_score,
    directed_score,
    fixed_pairs,
    load_model_vertices,
    matrix_from_bop,
    quotient_refit_residual,
    read_png,
    shape_equivalent,
    stable_hash,
    stable_seed,
    target_mask,
    transform,
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalized_moment(points, order):
    centered = np.asarray(points, float) - np.asarray(points, float).mean(axis=0)
    tensor = centered
    for _ in range(order - 1):
        tensor = np.einsum("n...,nj->n...j", tensor, centered)
    return tensor.mean(axis=0)


def moment_distance(predicted, observed, order):
    first = normalized_moment(predicted, order)
    second = normalized_moment(observed, order)
    return float(np.linalg.norm(first - second) / (np.linalg.norm(second) + 1e-12))


def frozen_scores(predicted, observed):
    centroid = float(np.linalg.norm(np.mean(predicted, axis=0) - np.mean(observed, axis=0)))
    moment2 = moment_distance(predicted, observed, 2)
    moment3 = moment_distance(predicted, observed, 3)
    moment4 = moment_distance(predicted, observed, 4)
    return {
        "centroid": centroid,
        "covariance": float(np.linalg.norm(normalized_moment(predicted, 2)
                                             - normalized_moment(observed, 2))),
        "moment3": moment3,
        "moment4": moment4,
        "moment234": moment2 + moment3 + moment4,
        "dense": dense_score(predicted, observed),
        "directed": directed_score(predicted, observed),
    }


def published_weld(camera0, camera1):
    has0 = "cam_R_w2c" in camera0 and "cam_t_w2c" in camera0
    has1 = "cam_R_w2c" in camera1 and "cam_t_w2c" in camera1
    if has0 != has1:
        raise ValueError("inconsistent published camera gauge")
    return camera_matrix(camera1) @ np.linalg.inv(camera_matrix(camera0)) if has0 else np.eye(4)


def choose_target(gt0, gt1, info0, info1):
    choices = []
    for index0, item0 in enumerate(gt0):
        for index1, item1 in enumerate(gt1):
            if int(item0["obj_id"]) != int(item1["obj_id"]):
                continue
            support = min(int(info0[index0]["px_count_visib"]),
                          int(info1[index1]["px_count_visib"]))
            pose0 = matrix_from_bop(item0["cam_R_m2c"], item0["cam_t_m2c"])
            pose1 = matrix_from_bop(item1["cam_R_m2c"], item1["cam_t_m2c"])
            displacement = float(np.linalg.norm(pose1[:3, 3] - pose0[:3, 3]))
            choices.append((support, -int(item0["obj_id"]), -displacement,
                            -index0, -index1, index0, index1))
    if not choices:
        raise ValueError("no common target")
    return max(choices)[-2:]


def process_pair(root, split, scene_id, first, second, metadata, model_cache):
    scene = root / split / f"{scene_id:06d}"
    cameras, ground_truth, information = metadata
    camera0, camera1 = cameras[str(first)], cameras[str(second)]
    gt0, gt1 = ground_truth[str(first)], ground_truth[str(second)]
    info0, info1 = information[str(first)], information[str(second)]
    index0, index1 = choose_target(gt0, gt1, info0, info1)
    object_id = int(gt0[index0]["obj_id"])
    mask0, mask1 = target_mask(scene, first, index0), target_mask(scene, second, index1)
    depth0 = read_png(scene / "depth" / f"{first:06d}.png")
    depth1 = read_png(scene / "depth" / f"{second:06d}.png")
    weld = published_weld(camera0, camera1)

    backgrounds = []
    for image_id, depth, mask, camera in ((first, depth0, mask0, camera0),
                                           (second, depth1, mask1, camera1)):
        loaded = backproject(depth, ~mask, camera,
                             stable_seed("tyol-background", scene_id, image_id),
                             BACKGROUND_CAP, BACKGROUND_MIN_POINTS)
        if loaded is None:
            raise ValueError("insufficient background support")
        backgrounds.append(loaded)
    residual = dense_score(apply_transform(weld, backgrounds[0][0]), backgrounds[1][0])
    record = {"pair": [first, second], "object_id": object_id,
              "gt_indices": [index0, index1],
              "background_raw_counts": [backgrounds[0][1], backgrounds[1][1]],
              "background_residual": residual,
              "qualified": bool(residual <= BACKGROUND_RESIDUAL_MAX),
              "rows": [], "excluded_candidates": []}
    if not record["qualified"]:
        record["reason"] = "background_weld_residual"
        return record

    clouds = []
    for image_id, depth, mask, camera in ((first, depth0, mask0, camera0),
                                           (second, depth1, mask1, camera1)):
        loaded = backproject(depth, mask, camera,
                             stable_seed("tyol-target", scene_id, image_id, object_id),
                             600, TARGET_MIN_POINTS)
        if loaded is None:
            record.update(qualified=False, reason="insufficient_target_support")
            return record
        clouds.append(loaded)
    record["target_raw_counts"] = [item[1] for item in clouds]
    points0, observed = clouds[0][0], clouds[1][0]
    pose0 = matrix_from_bop(gt0[index0]["cam_R_m2c"], gt0[index0]["cam_t_m2c"])
    pose1 = matrix_from_bop(gt1[index1]["cam_R_m2c"], gt1[index1]["cam_t_m2c"])
    executed_action = pose1 @ np.linalg.inv(pose0)
    reference = apply_transform(executed_action, points0)
    center = reference.mean(axis=0)

    if object_id not in model_cache:
        model_cache[object_id] = load_model_vertices(
            root / "models_eval" / f"obj_{object_id:06d}.ply")
    refit = quotient_refit_residual(reference, observed)
    candidates = sorted(candidate_deltas(center),
                        key=lambda item: stable_hash("tyol-candidate", scene_id, first, item[0]))
    for name, task, delta in candidates:
        if task == "rotation" and shape_equivalent(model_cache[object_id], pose1, delta):
            record["excluded_candidates"].append(
                {"candidate": name, "reason": "model_surface_equivalent_below_1mm"})
            continue
        opposed = apply_transform(delta, reference)
        reference_scores = frozen_scores(reference, observed)
        opposed_scores = frozen_scores(opposed, observed)
        row = {"sequence": f"{scene_id:06d}", "scene_id": scene_id,
               "pair": [first, second], "object_id": object_id,
               "candidate": name, "task": task, "scores": {}}
        for method in reference_scores:
            row["scores"][method] = {"reference": reference_scores[method],
                                     "opposed": opposed_scores[method]}
        row["scores"]["task_heuristic"] = dict(
            row["scores"]["centroid" if task == "translation" else "moment234"])
        row["scores"]["candidate_refit"] = {"reference": refit, "opposed": refit}
        record["rows"].append(row)
    return record


def find_split(root):
    choices = sorted(path.name for path in root.iterdir()
                     if path.is_dir() and path.name.startswith("test"))
    if len(choices) != 1:
        raise ValueError(f"expected one TYO-L test split, found {choices}")
    return choices[0]


def qualify_pair_without_target_scores(root, split, scene_id, first, second, metadata):
    scene = root / split / f"{scene_id:06d}"
    cameras, ground_truth, information = metadata
    camera0, camera1 = cameras[str(first)], cameras[str(second)]
    gt0, gt1 = ground_truth[str(first)], ground_truth[str(second)]
    info0, info1 = information[str(first)], information[str(second)]
    index0, index1 = choose_target(gt0, gt1, info0, info1)
    object_id = int(gt0[index0]["obj_id"])
    mask0, mask1 = target_mask(scene, first, index0), target_mask(scene, second, index1)
    depth0 = read_png(scene / "depth" / f"{first:06d}.png")
    depth1 = read_png(scene / "depth" / f"{second:06d}.png")
    weld = published_weld(camera0, camera1)
    background_residual = None
    raw_background, raw_target = [], []
    for image_id, depth, mask, camera in ((first, depth0, mask0, camera0),
                                           (second, depth1, mask1, camera1)):
        background = backproject(depth, ~mask, camera,
                                 stable_seed("tyol-background", scene_id, image_id),
                                 BACKGROUND_CAP, BACKGROUND_MIN_POINTS)
        target = backproject(depth, mask, camera,
                             stable_seed("tyol-premise-target", scene_id, image_id, object_id),
                             600, TARGET_MIN_POINTS)
        if background is None or target is None:
            return {"pair": [first, second], "object_id": object_id,
                    "qualified": False, "reason": "insufficient_support"}
        raw_background.append(background[1])
        raw_target.append(target[1])
        if len(raw_background) == 1:
            first_background = background[0]
        else:
            background_residual = dense_score(apply_transform(weld, first_background),
                                              background[0])
    return {"pair": [first, second], "object_id": object_id,
            "background_raw_counts": raw_background, "target_raw_counts": raw_target,
            "background_residual": background_residual,
            "qualified": bool(background_residual <= BACKGROUND_RESIDUAL_MAX),
            "reason": ("qualified" if background_residual <= BACKGROUND_RESIDUAL_MAX
                       else "background_weld_residual")}


def run_premises(root):
    base = root / "tyol"
    targets = json.loads((base / "test_targets_bop19.json").read_text(encoding="utf-8"))
    scene_ids = sorted({int(item["scene_id"]) for item in targets})
    split = find_split(root)
    scenes = []
    for scene_id in scene_ids:
        scene = root / split / f"{scene_id:06d}"
        metadata = tuple(json.loads((scene / name).read_text(encoding="utf-8")) for name in
                         ("scene_camera.json", "scene_gt.json", "scene_gt_info.json"))
        pairs = []
        for first, second in fixed_pairs(metadata[0].keys()):
            try:
                pairs.append(qualify_pair_without_target_scores(
                    root, split, scene_id, first, second, metadata))
            except (OSError, ValueError, KeyError, IndexError) as error:
                pairs.append({"pair": [first, second], "qualified": False,
                              "reason": f"qualification_error:{type(error).__name__}"})
        scenes.append({"scene_id": scene_id, "pairs": pairs,
                       "qualified": any(item["qualified"] for item in pairs)})
    return {"schema": "tyol_external_premises_v1", "split": split,
            "scene_count": len(scenes),
            "qualified_scene_count": sum(scene["qualified"] for scene in scenes),
            "target_scores_opened": False, "scenes": scenes}


def run(root):
    base = root / "tyol"
    targets = json.loads((base / "test_targets_bop19.json").read_text(encoding="utf-8"))
    scene_ids = sorted({int(item["scene_id"]) for item in targets})
    split = find_split(root)
    scenes, model_cache = [], {}
    for scene_id in scene_ids:
        scene = root / split / f"{scene_id:06d}"
        metadata = tuple(json.loads((scene / name).read_text(encoding="utf-8")) for name in
                         ("scene_camera.json", "scene_gt.json", "scene_gt_info.json"))
        records = []
        for first, second in fixed_pairs(metadata[0].keys()):
            try:
                records.append(process_pair(root, split, scene_id, first, second,
                                            metadata, model_cache))
            except (OSError, ValueError, KeyError, IndexError) as error:
                records.append({"pair": [first, second], "qualified": False,
                                "reason": f"qualification_error:{type(error).__name__}",
                                "rows": []})
        rows = [row for record in records for row in record["rows"]]
        scenes.append({"scene_id": scene_id, "sequence": f"{scene_id:06d}",
                       "pairs": records, "qualified": bool(rows), "rows": rows})
    rows = [row for scene in scenes for row in scene["rows"]]
    repo = Path(__file__).resolve().parents[1]
    return {"schema": "tyol_external_replication_v1", "split": split,
            "scene_count": len(scenes),
            "qualified_scene_count": sum(scene["qualified"] for scene in scenes),
            "protocol_sha256": sha256(repo / "PREREG_TYOL_EXTERNAL_REPLICATION_20260720.md"),
            "runner_sha256": sha256(Path(__file__)), "outcome_fields_read": False,
            "scenes": scenes, "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--premise-only", action="store_true")
    args = parser.parse_args()
    result = run_premises(args.root) if args.premise_only else run(args.root)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"scenes": result["scene_count"],
                      "qualified_scenes": result["qualified_scene_count"],
                      "comparisons": len(result.get("rows", []))}, indent=2))


if __name__ == "__main__":
    main()
