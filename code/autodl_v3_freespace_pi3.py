"""Pi3 reconstruction gate for counterfactual free-space evidence.

Uses the same per-frame GT-world upper-bound weld and GT object crop as the historical Gate-0
certificate. Ray projection can use either the GT cameras or Pi3's local points and camera poses.
The main tolerance is pre-fixed at 1% of scene extent; 0.5% and 2% are sensitivity checks.
"""
import argparse
import json
import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
sys.path.insert(0, "/root/autodl-tmp/predrep/code/Pi3")

import numpy as np
import torch

from autodl_v3_freespace_gate import (
    ROTATION_DOSES,
    TRANSLATION_DOSES,
    apply,
    auc,
    chamfer,
    freespace_violation,
    paired_win,
    rotate_about,
)
from autodl_v3_pi3_camera_probe import fit_pixel_map


DEVICE = "cuda"
TOLERANCES = (0.005, 0.01, 0.02)
VIEW_COUNTS = (1, 4)


def umeyama(source, target):
    source, target = np.asarray(source, np.float64), np.asarray(target, np.float64)
    source_mean, target_mean = source.mean(0), target.mean(0)
    source_centered, target_centered = source - source_mean, target - target_mean
    covariance = target_centered.T @ source_centered / len(source)
    left, singular, right_t = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(left) * np.linalg.det(right_t) < 0:
        correction[2, 2] = -1.0
    rotation = left @ correction @ right_t
    variance = np.sum(source_centered ** 2) / len(source)
    scale = float(np.trace(np.diag(singular) @ correction) / max(variance, 1e-12))
    translation = target_mean - scale * rotation @ source_mean
    return scale, rotation, translation


def apply_similarity(scale, rotation, translation, points):
    return (scale * (rotation @ points.T)).T + translation


def ransac_similarity(source, target, seed, iterations=120):
    rng = np.random.RandomState(seed)
    threshold = 0.03 * float(np.linalg.norm(target.max(0) - target.min(0)))
    best_mask, best_count = None, -1
    for _ in range(iterations):
        index = rng.choice(len(source), min(6, len(source)), replace=False)
        try:
            scale, rotation, translation = umeyama(source[index], target[index])
        except (ValueError, np.linalg.LinAlgError):
            continue
        error = np.linalg.norm(
            apply_similarity(scale, rotation, translation, source) - target, axis=1)
        inlier = error < threshold
        if int(inlier.sum()) > best_count:
            best_mask, best_count = inlier, int(inlier.sum())
    if best_mask is None or best_count < 30:
        raise ValueError("weld failed")
    return umeyama(source[best_mask], target[best_mask])


@torch.no_grad()
def reconstruct(model, images):
    tensor = torch.from_numpy(images).float().permute(0, 3, 1, 2).div(255.0).to(DEVICE)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        result = model(tensor[None])
    return {
        key: result[key][0].float().cpu().numpy()
        for key in ("points", "local_points", "camera_poses")
    }


def weld_to_world(predicted, ground_truth, seed):
    valid = np.isfinite(ground_truth[..., 0]).reshape(-1)
    predicted_flat, truth_flat = predicted.reshape(-1, 3), ground_truth.reshape(-1, 3)
    index = np.where(valid)[0]
    rng = np.random.RandomState(seed)
    index = index[rng.choice(len(index), min(3000, len(index)), replace=False)]
    transform = ransac_similarity(predicted_flat[index], truth_flat[index], seed)
    welded = apply_similarity(*transform, predicted_flat).reshape(predicted.shape)
    welded.reshape(-1, 3)[~valid] = np.nan
    return welded, transform


def inverse_similarity(scale, rotation, translation, points):
    """Map row-vector world points back into the Pi3 joint frame."""
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("similarity scale must be finite and positive")
    return ((points - translation) @ rotation) / scale


def freespace_violation_pi3(predicted_world, observed_local, camera_poses, pixel_maps,
                            joint_to_world, scene_scale, tolerance_fraction=0.002,
                            return_diagnostics=False):
    """One-sided ray violation using only Pi3's own camera frame and pixel map."""
    if not (len(observed_local) == len(camera_poses) == len(pixel_maps)):
        raise ValueError("observations, camera poses, and pixel maps must have equal lengths")
    scale, rotation, translation = joint_to_world
    predicted_joint = inverse_similarity(
        scale, rotation, translation, np.asarray(predicted_world, float))
    homogeneous = np.concatenate(
        [predicted_joint, np.ones((len(predicted_joint), 1))], axis=1)
    values = []
    projected_count = observed_count = testable_count = occluded_count = violating_count = 0
    for view, camera_pose in enumerate(camera_poses):
        joint_to_camera = np.linalg.inv(camera_pose)
        predicted_camera = (homogeneous @ joint_to_camera.T)[:, :3]
        predicted_depth = predicted_camera[:, 2]
        ray = np.stack([
            predicted_camera[:, 0] / np.maximum(predicted_depth, 1e-12),
            predicted_camera[:, 1] / np.maximum(predicted_depth, 1e-12),
            np.ones(len(predicted_depth)),
        ], axis=1)
        pixels = ray @ pixel_maps[view]
        finite_pixels = np.isfinite(pixels).all(axis=1)
        ui, vi = np.zeros(len(pixels), dtype=int), np.zeros(len(pixels), dtype=int)
        ui[finite_pixels] = np.rint(pixels[finite_pixels, 0]).astype(int)
        vi[finite_pixels] = np.rint(pixels[finite_pixels, 1]).astype(int)
        height, width = observed_local[view].shape[:2]
        inside = ((predicted_depth > 0.0) & finite_pixels &
                  (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height))
        if not np.any(inside):
            continue
        selected = np.where(inside)[0]
        projected_count += int(len(selected))
        observed_depth = observed_local[view, vi[selected], ui[selected], 2]
        finite = np.isfinite(observed_depth) & (observed_depth > 0.0)
        if not np.any(finite):
            continue
        selected, observed_depth = selected[finite], observed_depth[finite]
        gap_world = scale * (observed_depth - predicted_depth[selected])
        tolerance = tolerance_fraction * scene_scale
        observed_count += int(len(gap_world))
        violating_count += int(np.count_nonzero(gap_world > tolerance))
        occluded_count += int(np.count_nonzero(gap_world < -tolerance))
        testable_count += int(np.count_nonzero(gap_world >= -tolerance))
        values.extend(np.maximum(gap_world - tolerance, 0.0) / scene_scale)
    score = float(np.mean(values)) if values else float("nan")
    if not return_diagnostics:
        return score
    denominator = max(observed_count, 1)
    return score, {
        "projected_count": projected_count,
        "observed_count": observed_count,
        "testable_count": testable_count,
        "occluded_count": occluded_count,
        "violating_count": violating_count,
        "testable_fraction": testable_count / denominator,
        "occluded_fraction": occluded_count / denominator,
        "violating_fraction": violating_count / denominator,
    }


def score_records(records, views, tolerance):
    output = {"translation": {}, "rotation": {}}
    true = {
        metric: [row[("true", 0.0, views, tolerance)][metric] for row in records]
        for metric in ("surface", "free", "combined")
    }
    for kind, doses in (("translation", TRANSLATION_DOSES), ("rotation", ROTATION_DOSES)):
        for dose in doses:
            output[kind][str(dose)] = {}
            for metric in true:
                wrong = [row[(kind, dose, views, tolerance)][metric] for row in records]
                output[kind][str(dose)][metric] = {
                    "auroc": auc(true[metric], wrong),
                    "paired_win": paired_win(true[metric], wrong),
                }
    return output


def raw_profile(records, scene_ids, views, tolerance):
    metrics = ("surface", "free", "combined")
    raw = {
        "scene_ids": scene_ids,
        "true": {
            metric: [row[("true", 0.0, views, tolerance)][metric] for row in records]
            for metric in metrics
        },
        "translation": {},
        "rotation": {},
    }
    for kind, doses in (("translation", TRANSLATION_DOSES), ("rotation", ROTATION_DOSES)):
        for dose in doses:
            raw[kind][str(dose)] = {
                metric: [row[(kind, dose, views, tolerance)][metric] for row in records]
                for metric in metrics
            }
    return raw


def raw_availability_profile(records, scene_ids, views, tolerance):
    raw = {
        "scene_ids": scene_ids,
        "true": [row[("true", 0.0, views, tolerance)]["testable"] for row in records],
        "translation": {},
        "rotation": {},
    }
    for kind, doses in (("translation", TRANSLATION_DOSES), ("rotation", ROTATION_DOSES)):
        for dose in doses:
            raw[kind][str(dose)] = [
                row[(kind, dose, views, tolerance)]["testable"] for row in records]
    return raw


def run(path, scene_limit, seed, camera_mode="gt"):
    from pi3.models.pi3 import Pi3

    model = Pi3.from_pretrained("yyfz233/Pi3").to(DEVICE).eval()
    data = np.load(path, mmap_mode="r")
    images, world = data["images"], data["world_pts"]
    extrinsics, intrinsics = data["extr"], data["intr"]
    centers, radii = data["aabb"], data["radius"]
    actions, mover_count = data["action"], data["mover_cnt"]
    n_scene = min(scene_limit, len(images)) if scene_limit else len(images)
    records, scene_ids, failed_welds = [], [], 0
    for scene in range(n_scene):
        try:
            predicted0 = reconstruct(model, images[scene, 0])
            predicted1 = reconstruct(model, images[scene, 1])
            welded0, _ = weld_to_world(
                predicted0["points"], world[scene, 0], seed + 2 * scene)
            welded1, transform1 = weld_to_world(
                predicted1["points"], world[scene, 1], seed + 2 * scene + 1)
        except ValueError:
            failed_welds += 1
            continue
        valid_scene = np.isfinite(world[scene, 0, ..., 0])
        scene_points = world[scene, 0][valid_scene]
        scene_scale = float(np.linalg.norm(scene_points.max(0) - scene_points.min(0)))
        ground0, ground1 = world[scene, 0].reshape(-1, 3), world[scene, 1].reshape(-1, 3)
        reconstruction0, reconstruction1 = welded0.reshape(-1, 3), welded1.reshape(-1, 3)
        pixel_maps = []
        if camera_mode == "pi3":
            for view in range(len(predicted1["local_points"])):
                mapping, _ = fit_pixel_map(
                    predicted1["local_points"][view], seed=100 * scene + view)
                pixel_maps.append(mapping)
        for mover in range(int(mover_count[scene])):
            center0, center1 = centers[scene, mover]
            radius = float(radii[scene, mover])
            source_mask = np.isfinite(ground0[:, 0]) & (np.linalg.norm(ground0 - center0, axis=1) <= radius)
            target_mask = np.isfinite(ground1[:, 0]) & (np.linalg.norm(ground1 - center1, axis=1) <= radius)
            source, target = reconstruction0[source_mask], reconstruction1[target_mask]
            source, target = source[np.isfinite(source[:, 0])], target[np.isfinite(target[:, 0])]
            if len(source) < 50 or len(target) < 50:
                continue
            rng = np.random.RandomState(seed + 101 * scene + mover)
            if len(source) > 600:
                source = source[rng.choice(len(source), 600, replace=False)]
            if len(target) > 600:
                target = target[rng.choice(len(target), 600, replace=False)]
            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
            true_action = actions[scene, mover]
            candidates = [("true", 0.0, true_action)]
            for dose in TRANSLATION_DOSES:
                candidate = true_action.copy()
                candidate[:3, 3] += dose * direction
                candidates.append(("translation", dose, candidate))
            for dose in ROTATION_DOSES:
                candidates.append(("rotation", dose, rotate_about(true_action, dose, center1)))
            scored = {}
            for kind, dose, candidate in candidates:
                transformed = apply(candidate, source)
                surface = chamfer(transformed, target, seed=scene + mover) / scene_scale
                for views in VIEW_COUNTS:
                    for tolerance in TOLERANCES:
                        if camera_mode == "gt":
                            free = freespace_violation(
                                transformed, welded1[:views], extrinsics[scene, :views], intrinsics,
                                scene_scale, tolerance_fraction=tolerance)
                            free_diagnostics = None
                        else:
                            free, free_diagnostics = freespace_violation_pi3(
                                transformed, predicted1["local_points"][:views],
                                predicted1["camera_poses"][:views], pixel_maps[:views], transform1,
                                scene_scale, tolerance_fraction=tolerance,
                                return_diagnostics=True)
                        scored[(kind, dose, views, tolerance)] = {
                            "surface": surface,
                            "free": free,
                            "combined": surface + free,
                            "testable": (float("nan") if free_diagnostics is None else
                                         free_diagnostics["testable_fraction"]),
                        }
            records.append(scored)
            scene_ids.append(scene)
        print(f"  {scene + 1}/{n_scene} scenes, {len(records)} movers, weld_fail={failed_welds}", flush=True)
    profiles = {
        f"views{views}_tol{tolerance}": score_records(records, views, tolerance)
        for views in VIEW_COUNTS for tolerance in TOLERANCES
    }
    result = {"n_scene": n_scene, "n_mover": len(records), "failed_welds": failed_welds,
            "camera_mode": camera_mode,
            "main_profile": "views4_tol0.01", "profiles": profiles,
            "raw_main": raw_profile(records, scene_ids, 4, 0.01)}
    if camera_mode == "pi3":
        result["raw_availability_profiles"] = {
            f"views{views}_tol{tolerance}": raw_availability_profile(
                records, scene_ids, views, tolerance)
            for views in VIEW_COUNTS for tolerance in TOLERANCES
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", default="/root/autodl-tmp/predrep/c01/geocheck_gate0_scenes.npz")
    parser.add_argument("--scene-limit", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260718)
    parser.add_argument("--camera-mode", choices=("gt", "pi3"), default="gt")
    parser.add_argument("--output", default="/root/autodl-tmp/predrep/c01/v3_freespace_pi3.json")
    args = parser.parse_args()
    result = run(args.scenes, args.scene_limit, args.seed, camera_mode=args.camera_mode)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(f"Pi3 free-space gate: {result['n_mover']} movers, {result['failed_welds']} weld failures")
    main_profile = result["profiles"][result["main_profile"]]
    for kind in ("translation", "rotation"):
        print(kind)
        for dose, values in main_profile[kind].items():
            print(f"  {dose}: surface {values['surface']['auroc']:.3f}, "
                  f"free {values['free']['auroc']:.3f}, "
                  f"combined {values['combined']['auroc']:.3f}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
