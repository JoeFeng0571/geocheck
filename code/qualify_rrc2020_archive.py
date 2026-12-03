"""Score-blind archive and geometry qualification for selected RRC 2020 runs.

The implementation deliberately never reads Zarr root attributes, where goals and metrics live.
"""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


REQUIRED_ARRAYS = (
    "camera_matrices", "distortion_coefficients", "tf_world_to_cameras",
    "image_timestamps", "images", "filtered_object_pose/confidence",
    "filtered_object_pose/orientation", "filtered_object_pose/position",
)
CUBOID_EXTENTS = np.array([0.02, 0.02, 0.08], dtype=float)
MIN_NATIVE_CROP_DIMENSION = 15


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def quaternion_angle(first, second):
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    first = first / np.linalg.norm(first)
    second = second / np.linalg.norm(second)
    cosine = np.clip(abs(float(first @ second)), 0.0, 1.0)
    return 2.0 * np.arccos(cosine)


def quaternion_matrix_xyzw(quaternion):
    x, y, z, w = np.asarray(quaternion, dtype=float)
    norm = np.linalg.norm((x, y, z, w))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("invalid quaternion")
    x, y, z, w = np.array((x, y, z, w)) / norm
    return np.array((
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    ))


def pose_medoid(positions, orientations, indices):
    indices = np.asarray(indices, dtype=int)
    if len(indices) == 0:
        raise ValueError("empty medoid window")
    positions = np.asarray(positions, dtype=float)[indices]
    orientations = np.asarray(orientations, dtype=float)[indices]
    costs = np.zeros(len(indices), dtype=float)
    for first in range(len(indices)):
        translation = np.linalg.norm(positions - positions[first], axis=1) / 0.02
        rotation = np.array([quaternion_angle(orientations[first], item)
                             for item in orientations]) / np.deg2rad(10.0)
        costs[first] = np.sum(translation + rotation)
    return int(indices[int(np.argmin(costs))])


def _corners(position, orientation):
    signs = np.array(np.meshgrid((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5),
                                 indexing="ij")).reshape(3, -1).T
    local = signs * CUBOID_EXTENTS
    return local @ quaternion_matrix_xyzw(orientation).T + np.asarray(position, dtype=float)


def project_bbox(position, orientation, world_to_camera, camera_matrix, distortion,
                 image_shape=(270, 270)):
    world_to_camera = np.asarray(world_to_camera, dtype=float)
    camera_points = (_corners(position, orientation) @ world_to_camera[:3, :3].T
                     + world_to_camera[:3, 3])
    if (camera_points[:, 2] <= 1e-6).any():
        return None
    rotation_vector, _ = cv2.Rodrigues(world_to_camera[:3, :3])
    pixels, _ = cv2.projectPoints(
        _corners(position, orientation), rotation_vector, world_to_camera[:3, 3],
        np.asarray(camera_matrix, dtype=float), np.asarray(distortion, dtype=float))
    pixels = pixels.reshape(-1, 2)
    height, width = image_shape
    lower = np.maximum(np.floor(pixels.min(axis=0)), (0, 0))
    upper = np.minimum(np.ceil(pixels.max(axis=0)), (width - 1, height - 1))
    if (upper <= lower).any():
        return None
    return [float(lower[0]), float(lower[1]), float(upper[0]), float(upper[1])]


def qualify_archive(path):
    import zarr

    path = Path(path)
    root = zarr.open_group(str(path), mode="r")
    missing = [name for name in REQUIRED_ARRAYS if name not in root]
    if missing:
        return {"job_id": path.stem, "archive_sha256": _sha256(path),
                "archive_geometry_pass": False, "reasons": [f"missing:{name}" for name in missing]}

    matrices = np.asarray(root["camera_matrices"])
    distortion = np.asarray(root["distortion_coefficients"])
    transforms = np.asarray(root["tf_world_to_cameras"])
    timestamps = np.asarray(root["image_timestamps"])
    confidence = np.asarray(root["filtered_object_pose/confidence"])
    orientations = np.asarray(root["filtered_object_pose/orientation"])
    positions = np.asarray(root["filtered_object_pose/position"])
    images = root["images"]
    reasons = []

    count = len(timestamps)
    if count < 30:
        reasons.append("fewer_than_30_camera_samples")
    if images.shape[:2] != (count, 3):
        reasons.append("image_shape_mismatch")
    if matrices.shape != (3, 3, 3) or distortion.shape[0] != 3 or transforms.shape != (3, 4, 4):
        reasons.append("calibration_shape_mismatch")
    if not all(np.isfinite(item).all() for item in (matrices, distortion, transforms)):
        reasons.append("nonfinite_calibration")
    if not (len(confidence) == len(orientations) == len(positions) == count):
        reasons.append("pose_length_mismatch")
    if reasons:
        return {"job_id": path.stem, "archive_sha256": _sha256(path),
                "archive_geometry_pass": False, "reasons": reasons}

    windows = ((0.10, 0.20), (0.80, 0.90))
    endpoint_indices = []
    for lower, upper in windows:
        candidates = np.arange(int(np.floor(lower * count)), int(np.ceil(upper * count)))
        valid = (np.isfinite(positions[candidates]).all(axis=1)
                 & np.isfinite(orientations[candidates]).all(axis=1)
                 & np.isfinite(confidence[candidates]) & (confidence[candidates] > 0))
        candidates = candidates[valid]
        if len(candidates) == 0:
            reasons.append(f"no_valid_pose_in_window:{lower:.2f}-{upper:.2f}")
            continue
        endpoint_indices.append(pose_medoid(positions, orientations, candidates))
    if len(endpoint_indices) != 2:
        return {"job_id": path.stem, "archive_sha256": _sha256(path),
                "archive_geometry_pass": False, "reasons": reasons}

    first, second = endpoint_indices
    translation = float(np.linalg.norm(positions[second] - positions[first]))
    rotation = float(np.rad2deg(quaternion_angle(orientations[first], orientations[second])))
    if translation < 0.02 and rotation < 10.0:
        reasons.append("degenerate_actual_motion")

    endpoint_records = []
    for endpoint in endpoint_indices:
        boxes, decode = [], []
        raw_views = np.asarray(images[endpoint])
        for view in range(3):
            box = project_bbox(positions[endpoint], orientations[endpoint], transforms[view],
                               matrices[view], distortion[view], raw_views[view].shape)
            boxes.append(box)
            bgr = cv2.cvtColor(raw_views[view], cv2.COLOR_BAYER_BG2BGR)
            decode.append({"finite": bool(np.isfinite(bgr).all()),
                           "std": float(bgr.std()), "mean": float(bgr.mean())})
        usable = [box for box in boxes if box is not None
                  and box[2] - box[0] >= MIN_NATIVE_CROP_DIMENSION
                  and box[3] - box[1] >= MIN_NATIVE_CROP_DIMENSION]
        if len(usable) < 2:
            reasons.append(f"fewer_than_two_usable_crops:endpoint_{endpoint}")
        if sum(item["finite"] and item["std"] > 1.0 for item in decode) < 3:
            reasons.append(f"image_decode_failure:endpoint_{endpoint}")
        endpoint_records.append({
            "index": int(endpoint), "timestamp": float(timestamps[endpoint]),
            "pose_confidence": float(confidence[endpoint]),
            "position": positions[endpoint].astype(float).tolist(),
            "orientation_xyzw": orientations[endpoint].astype(float).tolist(),
            "bboxes_xyxy": boxes, "decode": decode,
        })

    return {
        "job_id": path.stem,
        "archive_sha256": _sha256(path),
        "n_camera_samples": count,
        "motion": {"translation_m": translation, "rotation_deg": rotation},
        "endpoints": endpoint_records,
        "archive_geometry_pass": not reasons,
        "background_model_gate": "pending",
        "reasons": reasons,
        "outcome_fields_read": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = qualify_archive(args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
