"""Outcome-blind reconstruction quality gate for the frozen RRC 2020 experiment.

This program deliberately has no candidate construction or scoring code. It reads only RGB,
calibration, and filtered object pose for the endpoint/crop geometry permitted by the preregistration.
Run one backbone at a time so that VGGT and Pi3 cannot be selected by a shared result.
"""

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from qualify_rrc2020_archive import pose_medoid, project_bbox


MODEL_SIZE = 518
OBJECT_EXPANSION = 0.20
STATIC_EXPANSION = 0.50
PHOTOMETRIC_THRESHOLD = 20.0
MIN_OBJECT_PER_VIEW = 200
MAX_OBJECT_PER_VIEW = 300
MIN_OBJECT_TOTAL = 500
MIN_STATIC_TOTAL = 2000
MIN_WELD_HALF = 800
WELD_BLOCK = 28
WELD_ITERATIONS = 160
WELD_INLIER_FRACTION = 0.03
MAX_WELD_RESIDUAL = 0.02
WELD_SCALE_RANGE = (0.5, 2.0)
MAX_CAMERA_RESIDUAL = 0.05
MAX_CAMERA_DISTANCE_ERROR = 0.20

FORBIDDEN_OUTPUT_TOKENS = (
    "candidate", "accuracy", "auc", "label", "success", "reward", "true", "wrong",
)


def stable_seed(value):
    return int.from_bytes(hashlib.sha256(str(value).encode("utf-8")).digest()[:4], "little")


def umeyama(source, target):
    """Fit an orientation-preserving 3D similarity mapping source to target."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3 or len(source) < 3:
        raise ValueError("similarity inputs must be matching Nx3 arrays with N >= 3")
    source_mean, target_mean = source.mean(0), target.mean(0)
    source_centered, target_centered = source - source_mean, target - target_mean
    covariance = target_centered.T @ source_centered / len(source)
    left, singular, right_t = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(left @ right_t) < 0:
        correction[-1, -1] = -1.0
    rotation = left @ correction @ right_t
    variance = float(np.sum(source_centered ** 2) / len(source))
    if variance <= 1e-12:
        raise ValueError("degenerate similarity source")
    scale = float(np.trace(np.diag(singular) @ correction) / variance)
    translation = target_mean - scale * rotation @ source_mean
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid similarity scale")
    return scale, rotation, translation


def apply_similarity(transform, points):
    scale, rotation, translation = transform
    points = np.asarray(points, dtype=np.float64)
    return scale * (points @ rotation.T) + translation


def robust_extent(points):
    points = np.asarray(points, dtype=np.float64)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 20:
        raise ValueError("insufficient points for scene extent")
    low, high = np.percentile(points, [1, 99], axis=0)
    extent = float(np.linalg.norm(high - low))
    if not np.isfinite(extent) or extent <= 1e-8:
        raise ValueError("degenerate scene extent")
    return extent


def ransac_similarity(source, target, seed, threshold, iterations=WELD_ITERATIONS):
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if len(source) < 4:
        raise ValueError("insufficient similarity correspondences")
    rng = np.random.RandomState(seed)
    best = None
    for _ in range(iterations):
        index = rng.choice(len(source), 4, replace=False)
        try:
            transform = umeyama(source[index], target[index])
        except (ValueError, np.linalg.LinAlgError):
            continue
        error = np.linalg.norm(apply_similarity(transform, source) - target, axis=1)
        inlier = error <= threshold
        if best is None or int(inlier.sum()) > int(best.sum()):
            best = inlier
    if best is None or int(best.sum()) < 20:
        raise ValueError("similarity RANSAC found insufficient consensus")
    return umeyama(source[best], target[best]), best


def expand_box(box, fraction, input_hw, output_hw=(MODEL_SIZE, MODEL_SIZE)):
    if box is None:
        return None
    input_h, input_w = input_hw
    output_h, output_w = output_hw
    x0, y0, x1, y1 = np.asarray(box, dtype=float)
    width, height = x1 - x0, y1 - y0
    x0 -= 0.5 * fraction * width
    x1 += 0.5 * fraction * width
    y0 -= 0.5 * fraction * height
    y1 += 0.5 * fraction * height
    return [
        float(np.clip(x0 * output_w / input_w, 0, output_w)),
        float(np.clip(y0 * output_h / input_h, 0, output_h)),
        float(np.clip(x1 * output_w / input_w, 0, output_w)),
        float(np.clip(y1 * output_h / input_h, 0, output_h)),
    ]


def box_mask(box, shape=(MODEL_SIZE, MODEL_SIZE)):
    mask = np.zeros(shape, dtype=bool)
    if box is None:
        return mask
    x0, y0, x1, y1 = box
    x0, y0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
    x1, y1 = min(shape[1], int(np.ceil(x1))), min(shape[0], int(np.ceil(y1)))
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = True
    return mask


def camera_centers_from_world_to_camera(world_to_camera):
    transforms = np.asarray(world_to_camera, dtype=np.float64)
    return np.stack([-item[:3, :3].T @ item[:3, 3] for item in transforms])


def camera_quality(predicted_centers, official_centers):
    predicted = np.asarray(predicted_centers, dtype=np.float64)
    official = np.asarray(official_centers, dtype=np.float64)
    transform = umeyama(predicted, official)
    official_extent = max(
        np.linalg.norm(official[i] - official[j]) for i in range(3) for j in range(i))
    residual = float(np.median(np.linalg.norm(
        apply_similarity(transform, predicted) - official, axis=1)) / official_extent)
    predicted_distances, official_distances = [], []
    for first in range(3):
        for second in range(first):
            predicted_distances.append(np.linalg.norm(predicted[first] - predicted[second]))
            official_distances.append(np.linalg.norm(official[first] - official[second]))
    predicted_distances = np.asarray(predicted_distances)
    official_distances = np.asarray(official_distances)
    if np.min(predicted_distances) <= 1e-8 or np.min(official_distances) <= 1e-8:
        raise ValueError("degenerate camera triangle")
    distance_scale = float(np.median(official_distances / predicted_distances))
    per_edge_error = np.abs(distance_scale * predicted_distances / official_distances - 1.0)
    distance_error = float(np.median(per_edge_error))
    return {
        "normalized_center_residual": residual,
        "pairwise_distance_error": distance_error,
        "per_edge_fractional_errors": per_edge_error.astype(float).tolist(),
        "predicted_centers": predicted.astype(float).tolist(),
        "pass": bool(residual <= MAX_CAMERA_RESIDUAL
                     and distance_error <= MAX_CAMERA_DISTANCE_ERROR),
    }, transform


def decode_and_resize(raw_views):
    decoded = []
    for raw in np.asarray(raw_views):
        rgb = cv2.cvtColor(raw, cv2.COLOR_BAYER_BG2RGB)
        resized = Image.fromarray(rgb).resize((MODEL_SIZE, MODEL_SIZE), Image.Resampling.BICUBIC)
        decoded.append(np.asarray(resized, dtype=np.uint8))
    return np.stack(decoded)


def endpoint_indices(root):
    positions = np.asarray(root["filtered_object_pose/position"])
    orientations = np.asarray(root["filtered_object_pose/orientation"])
    confidence = np.asarray(root["filtered_object_pose/confidence"])
    count = len(positions)
    endpoints = []
    for lower, upper in ((0.10, 0.20), (0.80, 0.90)):
        choices = np.arange(int(np.floor(lower * count)), int(np.ceil(upper * count)))
        valid = (np.isfinite(positions[choices]).all(axis=1)
                 & np.isfinite(orientations[choices]).all(axis=1)
                 & np.isfinite(confidence[choices]) & (confidence[choices] > 0))
        endpoints.append(pose_medoid(positions, orientations, choices[valid]))
    return endpoints


def endpoint_boxes(root, endpoint, expansion):
    position = np.asarray(root["filtered_object_pose/position"])[endpoint]
    orientation = np.asarray(root["filtered_object_pose/orientation"])[endpoint]
    transforms = np.asarray(root["tf_world_to_cameras"])
    matrices = np.asarray(root["camera_matrices"])
    distortion = np.asarray(root["distortion_coefficients"])
    raw_views = np.asarray(root["images"][endpoint])
    boxes = []
    for view in range(3):
        native = project_bbox(position, orientation, transforms[view], matrices[view],
                              distortion[view], raw_views[view].shape)
        boxes.append(expand_box(native, expansion, raw_views[view].shape))
    return boxes


@torch.no_grad()
def reconstruct_vggt(images, model):
    sys.path.insert(0, "/root/autodl-tmp/predrep/code/vggt")
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    tensor = torch.from_numpy(images.copy()).float().permute(0, 3, 1, 2).div(255).cuda()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        result = model(tensor[None])
    extrinsic, intrinsic = pose_encoding_to_extri_intri(result["pose_enc"], tensor.shape[-2:])
    depth = result["depth"][0].float().cpu().numpy()
    extrinsic_np = extrinsic[0].float().cpu().numpy()
    intrinsic_np = intrinsic[0].float().cpu().numpy()
    points = unproject_depth_map_to_point_map(depth, extrinsic_np, intrinsic_np)
    confidence = result["depth_conf"][0].float().cpu().numpy()
    centers = camera_centers_from_world_to_camera(extrinsic_np)
    return points, confidence, centers


@torch.no_grad()
def reconstruct_pi3(images, model):
    tensor = torch.from_numpy(images.copy()).float().permute(0, 3, 1, 2).div(255).cuda()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        result = model(tensor[None])
    points = result["points"][0].float().cpu().numpy()
    confidence = torch.sigmoid(result["conf"][0, ..., 0]).float().cpu().numpy()
    poses = result["camera_poses"][0].float().cpu().numpy()
    centers = poses[:, :3, 3]
    return points, confidence, centers


def load_backbone(name):
    if name == "vggt":
        sys.path.insert(0, "/root/autodl-tmp/predrep/code/vggt")
        from vggt.models.vggt import VGGT
        model = VGGT.from_pretrained("/root/autodl-tmp/predrep/ckpt/vggt").cuda().eval()
        return model, reconstruct_vggt
    if name == "pi3":
        sys.path.insert(0, "/root/autodl-tmp/predrep/code/Pi3")
        from pi3.models.pi3 import Pi3
        snapshot = ("/root/autodl-tmp/hf/hub/models--yyfz233--Pi3/snapshots/"
                    "ae722e7039287d0c8fde9f11f197f804f44b510c")
        model = Pi3.from_pretrained(snapshot).cuda().eval()
        return model, reconstruct_pi3
    raise ValueError(f"unsupported backbone: {name}")


def object_diagnostics(points, confidence, boxes):
    per_view = []
    total = 0
    for view, box in enumerate(boxes):
        mask = box_mask(box)
        finite = np.isfinite(points[view]).all(axis=-1) & np.isfinite(confidence[view]) & mask
        values = confidence[view][finite]
        if len(values):
            finite &= confidence[view] >= np.median(values)
        count = int(finite.sum())
        retained = min(count, MAX_OBJECT_PER_VIEW)
        total += retained
        per_view.append({"upper_half_count": count, "retained_count": retained,
                         "pass": bool(count >= MIN_OBJECT_PER_VIEW)})
    usable = sum(item["pass"] for item in per_view)
    return {"views": per_view, "retained_total": total,
            "pass": bool(usable >= 2 and total >= MIN_OBJECT_TOTAL)}


def static_correspondences(images, points, confidence, boxes_static):
    source, target, coordinates = [], [], []
    for view in range(3):
        excluded = box_mask(boxes_static[0][view]) | box_mask(boxes_static[1][view])
        photometric = np.median(np.abs(
            images[1][view].astype(float) - images[0][view].astype(float)), axis=-1)
        finite = (np.isfinite(points[0][view]).all(axis=-1)
                  & np.isfinite(points[1][view]).all(axis=-1)
                  & np.isfinite(confidence[0][view]) & np.isfinite(confidence[1][view]))
        base = finite & ~excluded & (photometric <= PHOTOMETRIC_THRESHOLD)
        if np.any(base):
            conf0 = confidence[0][view][base]
            conf1 = confidence[1][view][base]
            base &= ((confidence[0][view] >= np.median(conf0))
                     & (confidence[1][view] >= np.median(conf1)))
        yy, xx = np.where(base)
        source.append(points[1][view][base])
        target.append(points[0][view][base])
        coordinates.append(np.stack((np.full(len(yy), view), yy, xx), axis=1))
    if not source:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 3), dtype=int)
    return np.concatenate(source), np.concatenate(target), np.concatenate(coordinates)


def weld_quality(source, target, coordinates, seed):
    if len(source) < MIN_STATIC_TOTAL:
        return {"support_count": int(len(source)), "pass": False,
                "reason": "insufficient_static_support"}, None
    checker = ((coordinates[:, 1] // WELD_BLOCK + coordinates[:, 2] // WELD_BLOCK
                + coordinates[:, 0] + seed) % 2) == 0
    anchor, heldout = np.where(checker)[0], np.where(~checker)[0]
    if len(anchor) < MIN_WELD_HALF or len(heldout) < MIN_WELD_HALF:
        return {"support_count": int(len(source)), "anchor_count": int(len(anchor)),
                "heldout_count": int(len(heldout)), "pass": False,
                "reason": "insufficient_weld_half"}, None
    extent = robust_extent(target)
    transform, inlier = ransac_similarity(
        source[anchor], target[anchor], seed, WELD_INLIER_FRACTION * extent)
    error = np.linalg.norm(apply_similarity(transform, source[heldout]) - target[heldout], axis=1)
    normalized = float(np.median(error) / extent)
    scale = float(transform[0])
    passed = (normalized <= MAX_WELD_RESIDUAL
              and WELD_SCALE_RANGE[0] <= scale <= WELD_SCALE_RANGE[1])
    return {
        "support_count": int(len(source)), "anchor_count": int(len(anchor)),
        "heldout_count": int(len(heldout)), "anchor_inlier_count": int(inlier.sum()),
        "scene_extent": extent, "scale": scale, "heldout_normalized_residual": normalized,
        "pass": bool(passed),
    }, transform


def assert_safe_schema(payload):
    def walk(value):
        if isinstance(value, dict):
            for key, child in value.items():
                lowered = key.lower()
                if any(token in lowered for token in FORBIDDEN_OUTPUT_TOKENS):
                    raise RuntimeError(f"forbidden quality-output key: {key}")
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)
    walk(payload)


def run_quality(archive, backbone, loaded=None):
    import zarr

    root = zarr.open_group(str(archive), mode="r")
    endpoints = endpoint_indices(root)
    images = np.stack([decode_and_resize(root["images"][index]) for index in endpoints])
    object_boxes = [[endpoint_boxes(root, index, OBJECT_EXPANSION)[view] for view in range(3)]
                    for index in endpoints]
    static_boxes = [[endpoint_boxes(root, index, STATIC_EXPANSION)[view] for view in range(3)]
                    for index in endpoints]
    official_centers = camera_centers_from_world_to_camera(np.asarray(root["tf_world_to_cameras"]))
    model, reconstruct = loaded if loaded is not None else load_backbone(backbone)
    points, confidence, centers = [], [], []
    for endpoint_images in images:
        endpoint_points, endpoint_confidence, endpoint_centers = reconstruct(endpoint_images, model)
        points.append(endpoint_points)
        confidence.append(endpoint_confidence)
        centers.append(endpoint_centers)
    points, confidence = np.stack(points), np.stack(confidence)
    camera_records = [camera_quality(item, official_centers)[0] for item in centers]
    object_records = [object_diagnostics(points[index], confidence[index], object_boxes[index])
                      for index in range(2)]
    source, target, coordinates = static_correspondences(
        images, points, confidence, static_boxes)
    weld, _ = weld_quality(source, target, coordinates, stable_seed(Path(archive).stem))
    passed = (all(item["pass"] for item in camera_records)
              and all(item["pass"] for item in object_records) and weld["pass"])
    payload = {
        "schema": "rrc2020_reconstruction_quality_v1",
        "job_id": Path(archive).stem,
        "backbone": backbone,
        "endpoint_indices": [int(item) for item in endpoints],
        "camera_geometry": camera_records,
        "object_support": object_records,
        "static_weld": weld,
        "quality_pass": bool(passed),
        "outcome_fields_read": False,
    }
    assert_safe_schema(payload)
    return payload


def run_batch(manifest, archive_dir, qualification_dir, output_dir, backbone, selection="primary"):
    manifest_payload = json.loads(Path(manifest).read_text(encoding="utf-8"))
    records = (manifest_payload["primary"] + manifest_payload["reserve"]
               if selection == "all" else manifest_payload[selection])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    loaded = load_backbone(backbone)
    results = []
    for offset, record in enumerate(records, 1):
        job_id = str(record["job_id"])
        qualification_path = Path(qualification_dir) / f"{job_id}.json"
        if not qualification_path.exists():
            payload = {"schema": "rrc2020_reconstruction_quality_v1", "job_id": job_id,
                       "backbone": backbone, "quality_pass": False,
                       "reason": "qualification_missing", "outcome_fields_read": False}
        else:
            qualification = json.loads(qualification_path.read_text(encoding="utf-8"))
            if not qualification.get("archive_geometry_pass", False):
                payload = {"schema": "rrc2020_reconstruction_quality_v1", "job_id": job_id,
                           "backbone": backbone, "quality_pass": False,
                           "reason": "archive_geometry_failed", "outcome_fields_read": False}
            else:
                try:
                    payload = run_quality(Path(archive_dir) / f"{job_id}.zip", backbone, loaded)
                except Exception as error:  # Preserve failures; never replace a run by outcome.
                    payload = {"schema": "rrc2020_reconstruction_quality_v1", "job_id": job_id,
                               "backbone": backbone, "quality_pass": False,
                               "reason": f"reconstruction_exception:{type(error).__name__}:{error}",
                               "outcome_fields_read": False}
        assert_safe_schema(payload)
        (output_dir / f"{job_id}.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        results.append(payload)
        print(json.dumps({"backbone": backbone, "job_id": job_id,
                          "quality_pass": payload["quality_pass"],
                          "progress": f"{offset}/{len(records)}"}), flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    pass_count = sum(item["quality_pass"] for item in results)
    summary = {"schema": "rrc2020_reconstruction_quality_summary_v1", "backbone": backbone,
               "run_count": len(results), "pass_count": int(pass_count),
               "fail_count": int(len(results) - pass_count),
               "pass_fraction": float(pass_count / len(results)), "outcome_fields_read": False}
    assert_safe_schema(summary)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path, nargs="?")
    parser.add_argument("--backbone", choices=("vggt", "pi3"), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--archive-dir", type=Path)
    parser.add_argument("--qualification-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--selection", choices=("primary", "reserve", "all"), default="primary")
    args = parser.parse_args()
    if args.manifest is not None:
        if args.archive is not None or args.output is not None:
            parser.error("batch mode cannot use archive or --output")
        if any(item is None for item in (args.archive_dir, args.qualification_dir, args.output_dir)):
            parser.error("batch mode requires --archive-dir, --qualification-dir, and --output-dir")
        result = run_batch(args.manifest, args.archive_dir, args.qualification_dir,
                           args.output_dir, args.backbone, args.selection)
    else:
        if args.archive is None or args.output is None:
            parser.error("single mode requires archive and --output")
        result = run_quality(args.archive, args.backbone)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
