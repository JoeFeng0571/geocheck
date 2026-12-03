"""Frozen metric-RGBD candidate experiment for untouched DexYCB subject 10."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial import cKDTree


DEPTH_SCALE = 0.001
DEPTH_RANGE = (0.10, 2.00)
MIN_POINTS = 200
POINT_CAPS = (300, 600)
MIN_CAMERAS = 3
TRANSLATION = 0.04
ROTATION = np.deg2rad(20.0)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stable_seed(*items):
    value = ":".join(map(str, items)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "little")


def stable_hash(*items):
    value = ":".join(map(str, items)).encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def transform(rotation=None, translation=None):
    output = np.eye(4)
    if rotation is not None:
        output[:3, :3] = np.asarray(rotation, float)
    if translation is not None:
        output[:3, 3] = np.asarray(translation, float)
    return output


def rotation_axis(axis, angle):
    axis = np.asarray(axis, float)
    axis /= np.linalg.norm(axis)
    cross = np.array(((0.0, -axis[2], axis[1]),
                      (axis[2], 0.0, -axis[0]),
                      (-axis[1], axis[0], 0.0)))
    return np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * (cross @ cross)


def apply_transform(matrix, points):
    points = np.asarray(points, float)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def pose_matrix(pose):
    pose = np.asarray(pose, float)
    if pose.shape != (3, 4) or not np.isfinite(pose).all():
        raise ValueError("pose must be a finite 3x4 matrix")
    rotation = pose[:, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-2)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=2e-2)):
        raise ValueError("pose rotation is invalid")
    return np.vstack((pose, np.array((0.0, 0.0, 0.0, 1.0))))


def rotation_geodesic(first, second):
    relative = np.asarray(first)[:3, :3].T @ np.asarray(second)[:3, :3]
    return float(np.arccos(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)))


def pose_distance(first, second):
    translation = np.linalg.norm(first[:3, 3] - second[:3, 3]) / 0.02
    rotation = rotation_geodesic(first, second) / np.deg2rad(10.0)
    return float(translation + rotation)


def medoid_index(indices, poses):
    if len(indices) == 0 or len(indices) != len(poses):
        raise ValueError("medoid inputs must be nonempty and aligned")
    distance = np.array([[pose_distance(a, b) for b in poses] for a in poses])
    return int(indices[int(np.argmin(distance.sum(axis=1)))])


def backproject(depth, segmentation, object_id, intrinsics, seed, cap):
    depth = np.asarray(depth, float) * DEPTH_SCALE
    segmentation = np.asarray(segmentation)
    if depth.shape != segmentation.shape:
        raise ValueError("depth and segmentation shapes differ")
    valid = ((segmentation == object_id) & np.isfinite(depth)
             & (depth >= DEPTH_RANGE[0]) & (depth <= DEPTH_RANGE[1]))
    y, x = np.nonzero(valid)
    raw_count = len(x)
    if raw_count < MIN_POINTS:
        return None
    z = depth[y, x]
    points = np.column_stack(((x - intrinsics["ppx"]) * z / intrinsics["fx"],
                              (y - intrinsics["ppy"]) * z / intrinsics["fy"], z))
    if len(points) > cap:
        index = np.random.RandomState(seed).choice(len(points), cap, replace=False)
        points = points[np.sort(index)]
    return points, int(raw_count)


def trimmed_mean(values, trim=0.2):
    values = np.sort(np.asarray(values, float))
    keep = max(1, int(np.floor((1.0 - trim) * len(values))))
    return float(values[:keep].mean())


def directed_score(source, target, trim=0.2):
    distance, _ = cKDTree(np.asarray(target, float)).query(np.asarray(source, float), k=1)
    return trimmed_mean(distance, trim)


def dense_score(source, target, trim=0.2):
    return 0.5 * (directed_score(source, target, trim)
                  + directed_score(target, source, trim))


def rigid_fit(source, target):
    source, target = np.asarray(source, float), np.asarray(target, float)
    source_mean, target_mean = source.mean(0), target.mean(0)
    covariance = (target - target_mean).T @ (source - source_mean)
    left, _, right_t = np.linalg.svd(covariance)
    rotation = left @ right_t
    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1
        rotation = left @ right_t
    return transform(rotation, target_mean - rotation @ source_mean)


def quotient_refit_residual(source, target, iterations=30):
    """Optimize once in the quotient; every rigid candidate has this same infimum."""
    aligned = np.asarray(source, float).copy()
    aligned += np.asarray(target).mean(0) - aligned.mean(0)
    previous = np.inf
    tree = cKDTree(np.asarray(target, float))
    for _ in range(iterations):
        distance, nearest = tree.query(aligned, k=1)
        cutoff = np.quantile(distance, 0.8)
        keep = distance <= cutoff
        update = rigid_fit(aligned[keep], np.asarray(target)[nearest[keep]])
        aligned = apply_transform(update, aligned)
        current = trimmed_mean(distance)
        if abs(previous - current) <= 1e-8:
            break
        previous = current
    return dense_score(aligned, target)


def covariance(points):
    centered = np.asarray(points, float) - np.asarray(points, float).mean(0)
    return centered.T @ centered / len(centered)


def method_scores(predicted, observed):
    return {
        "centroid": float(np.linalg.norm(predicted.mean(0) - observed.mean(0))),
        "covariance": float(np.linalg.norm(covariance(predicted) - covariance(observed), ord="fro")),
        "dense": dense_score(predicted, observed),
        "directed": directed_score(predicted, observed),
    }


def candidate_motions(pose0, pose1):
    inverse0 = np.linalg.inv(pose0)
    candidates = []
    for axis_index, axis_name in enumerate("xyz"):
        for sign in (-1, 1):
            delta = np.zeros(3)
            delta[axis_index] = sign * TRANSLATION
            endpoint = transform(translation=delta) @ pose1
            candidates.append((f"t{axis_name}{sign:+d}", "translation", endpoint @ inverse0))
    for axis_index, axis_name in enumerate("xy"):
        axis = np.eye(3)[axis_index]
        for sign in (-1, 1):
            endpoint = pose1 @ transform(rotation_axis(axis, sign * ROTATION))
            candidates.append((f"r{axis_name}{sign:+d}", "rotation", endpoint @ inverse0))
    return pose1 @ inverse0, candidates


def read_pose(label_path, grasp_index):
    with np.load(label_path) as payload:
        poses = payload["pose_y"]
        if grasp_index >= len(poses):
            raise ValueError("grasp index exceeds pose array")
        return pose_matrix(poses[grasp_index])


def select_endpoints(sequence, meta):
    serial = meta["serials"][0]
    camera = sequence / serial
    count = int(meta["num_frames"])
    output = []
    for lower, upper in ((0.10, 0.20), (0.80, 0.90)):
        indices, poses = [], []
        for index in range(int(np.floor(lower * count)), int(np.ceil(upper * count))):
            path = camera / f"labels_{index:06d}.npz"
            if not path.exists():
                continue
            try:
                pose = read_pose(path, int(meta["ycb_grasp_ind"]))
            except (ValueError, KeyError, OSError):
                continue
            indices.append(index)
            poses.append(pose)
        output.append(medoid_index(np.asarray(indices), poses))
    return output


def intrinsics_for(root, serial):
    path = root / "calibration" / "intrinsics" / f"{serial}_640x480.yml"
    with path.open("r", encoding="utf-8") as handle:
        return yaml.load(handle, Loader=yaml.FullLoader)["color"]


def load_cloud(camera, frame, object_id, intrinsics, seed, cap):
    depth_path = camera / f"aligned_depth_to_color_{frame:06d}.png"
    depth = (cv2.imdecode(np.fromfile(depth_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
             if depth_path.exists() else None)
    if depth is None:
        return None
    label_path = camera / f"labels_{frame:06d}.npz"
    if not label_path.exists():
        return None
    with np.load(label_path) as label:
        segmentation = label["seg"]
    return backproject(depth, segmentation, object_id, intrinsics, seed, cap)


def process_sequence(root, sequence):
    with (sequence / "meta.yml").open("r", encoding="utf-8") as handle:
        meta = yaml.load(handle, Loader=yaml.FullLoader)
    endpoints = select_endpoints(sequence, meta)
    selection_camera = sequence / meta["serials"][0]
    pose0 = read_pose(selection_camera / f"labels_{endpoints[0]:06d}.npz",
                      int(meta["ycb_grasp_ind"]))
    pose1 = read_pose(selection_camera / f"labels_{endpoints[1]:06d}.npz",
                      int(meta["ycb_grasp_ind"]))
    translation_motion = float(np.linalg.norm(pose1[:3, 3] - pose0[:3, 3]))
    rotation_motion = rotation_geodesic(pose0, pose1)
    motion_qualified = translation_motion >= 0.02 or rotation_motion >= np.deg2rad(10.0)
    object_id = int(meta["ycb_ids"][int(meta["ycb_grasp_ind"])])
    result = {"sequence": sequence.name, "object_id": object_id, "endpoints": endpoints,
              "translation_motion": translation_motion,
              "rotation_motion_degrees": float(np.rad2deg(rotation_motion)),
              "motion_qualified": bool(motion_qualified), "cameras": [], "rows": []}
    if not motion_qualified:
        result["reason"] = "motion_below_gate"
        return result

    for camera_index, serial in enumerate(meta["serials"]):
        camera = sequence / serial
        intrinsics = intrinsics_for(root, serial)
        clouds = {}
        for cap in POINT_CAPS:
            pair = [load_cloud(camera, endpoint, object_id, intrinsics,
                               stable_seed(sequence.name, serial, endpoint, cap), cap)
                    for endpoint in endpoints]
            if any(item is None for item in pair):
                continue
            clouds[cap] = [item[0] for item in pair]
            raw_counts = [item[1] for item in pair]
        camera_record = {"serial": str(serial), "camera_index": int(camera_index),
                         "qualified": 600 in clouds,
                         "point_counts": ({str(cap): [len(item) for item in pair]
                                           for cap, pair in clouds.items()}),
                         "raw_point_counts": (raw_counts if 600 in clouds else [])}
        result["cameras"].append(camera_record)
        if 600 not in clouds:
            continue
        label_paths = [camera / f"labels_{endpoint:06d}.npz" for endpoint in endpoints]
        local_pose0, local_pose1 = [read_pose(path, int(meta["ycb_grasp_ind"]))
                                    for path in label_paths]
        true_motion, candidates = candidate_motions(local_pose0, local_pose1)
        refit = quotient_refit_residual(*clouds[600])
        order = sorted(candidates, key=lambda item: stable_hash(sequence.name, serial, item[0]))
        for name, task, wrong_motion in order:
            row = {"sequence": sequence.name, "object_id": object_id, "camera": str(serial),
                   "camera_index": int(camera_index),
                   "candidate": name, "task": task, "scores": {}}
            for cap, pair in clouds.items():
                observed = pair[1]
                true_predicted = apply_transform(true_motion, pair[0])
                wrong_predicted = apply_transform(wrong_motion, pair[0])
                true_scores = method_scores(true_predicted, observed)
                wrong_scores = method_scores(wrong_predicted, observed)
                for method in ("centroid", "covariance", "dense", "directed"):
                    key = f"{method}_{cap}"
                    row["scores"][key] = {"reference": true_scores[method],
                                          "opposed": wrong_scores[method]}
            heuristic = "centroid_600" if task == "translation" else "covariance_600"
            row["scores"]["task_heuristic"] = dict(row["scores"][heuristic])
            row["scores"]["candidate_refit"] = {"reference": refit, "opposed": refit}
            result["rows"].append(row)

    qualified = sum(camera["qualified"] for camera in result["cameras"])
    result["qualified_camera_count"] = qualified
    result["qualified"] = qualified >= MIN_CAMERAS
    if not result["qualified"]:
        result["reason"] = "fewer_than_three_depth_views"
        result["rows"] = []
    return result


def run(root, subject):
    subject_root = root / subject
    sequences = sorted((path for path in subject_root.iterdir() if (path / "meta.yml").exists()),
                       key=lambda path: stable_hash("geocheck-dexycb-v1", path.name))
    results = []
    for sequence in sequences:
        try:
            results.append(process_sequence(root, sequence))
        except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
            results.append({"sequence": sequence.name, "qualified": False,
                            "reason": f"qualification_error:{type(error).__name__}", "rows": []})
    rows = [row for sequence in results for row in sequence["rows"]]
    toolkit = root / "toolkit"
    revision = "unavailable"
    head = toolkit / ".git" / "refs" / "heads" / "master"
    if head.exists():
        revision = head.read_text(encoding="ascii").strip()
    return {"schema": "dexycb_external_boundary_v1", "subject": subject,
            "sequence_count": len(results), "qualified_sequence_count": sum(
                item.get("qualified", False) for item in results),
            "protocol_sha256": sha256(
                Path(__file__).resolve().parents[1] / "PREREG_DEXYCB_EXTERNAL_BOUNDARY_20260720.md"),
            "runner_sha256": sha256(Path(__file__)), "toolkit_revision": revision,
            "sequences": results, "rows": rows, "outcome_fields_read": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--subject", default="20201022-subject-10")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root, args.subject)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"sequences": result["sequence_count"],
                      "qualified": result["qualified_sequence_count"],
                      "comparisons": len(result["rows"]), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
