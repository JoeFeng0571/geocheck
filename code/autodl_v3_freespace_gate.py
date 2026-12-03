"""Oracle-geometry gate for counterfactual free-space evidence.

This is an upper-bound mechanism test on the existing Gate-0 renders.  It compares the current
positive-surface Chamfer with a one-sided ray violation: if a candidate predicts object matter closer
than the surface actually observed at a frame-1 pixel, that predicted matter lies in observed free
space.  Hidden/behind-surface predictions are not penalized.
"""
import argparse
import json

import numpy as np


TRANSLATION_DOSES = (0.005, 0.01, 0.02, 0.04, 0.08)
ROTATION_DOSES = (2.0, 5.0, 10.0, 15.0, 30.0)


def apply(transform, points):
    return (transform[:3, :3] @ points.T).T + transform[:3, 3]


def chamfer(left, right, cap=500, seed=0):
    rng = np.random.RandomState(seed)
    if len(left) > cap:
        left = left[rng.choice(len(left), cap, replace=False)]
    if len(right) > cap:
        right = right[rng.choice(len(right), cap, replace=False)]
    distance = np.linalg.norm(left[:, None, :] - right[None, :, :], axis=-1)
    return float(0.5 * (distance.min(1).mean() + distance.min(0).mean()))


def project(points, cam_to_world, intrinsics):
    world_to_cam = np.linalg.inv(cam_to_world)
    homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    camera = (homogeneous @ world_to_cam.T)[:, :3]
    depth = -camera[:, 2]
    u = camera[:, 0] / np.maximum(depth, 1e-12) * intrinsics[0, 0] + intrinsics[0, 2]
    v = -camera[:, 1] / np.maximum(depth, 1e-12) * intrinsics[1, 1] + intrinsics[1, 2]
    return u, v, depth


def freespace_violation(predicted, observed_world, extrinsics, intrinsics, scene_scale,
                        tolerance_fraction=0.002):
    values = []
    for view, cam_to_world in enumerate(extrinsics):
        image = observed_world[view]
        height, width = image.shape[:2]
        u, v, predicted_depth = project(predicted, cam_to_world, intrinsics)
        ui, vi = np.rint(u).astype(int), np.rint(v).astype(int)
        inside = ((predicted_depth > 0.0) & (ui >= 0) & (ui < width) &
                  (vi >= 0) & (vi < height))
        if not np.any(inside):
            continue
        selected = np.where(inside)[0]
        observed_points = image[vi[selected], ui[selected]]
        finite = np.isfinite(observed_points[:, 0])
        if not np.any(finite):
            continue
        selected = selected[finite]
        observed_points = observed_points[finite]
        _, _, observed_depth = project(observed_points, cam_to_world, intrinsics)
        gap = observed_depth - predicted_depth[selected]
        tolerance = tolerance_fraction * scene_scale
        values.extend(np.maximum(gap - tolerance, 0.0) / scene_scale)
    return float(np.mean(values)) if values else float("nan")


def rotate_about(transform, degrees, center):
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    error = np.eye(4)
    error[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    error[:3, 3] = center - error[:3, :3] @ center
    return error @ transform


def auc(negative, positive):
    negative, positive = np.asarray(negative, float), np.asarray(positive, float)
    difference = positive[:, None] - negative[None, :]
    return float((np.count_nonzero(difference > 0) +
                  0.5 * np.count_nonzero(difference == 0)) / difference.size)


def paired_win(negative, positive):
    negative, positive = np.asarray(negative, float), np.asarray(positive, float)
    return float(np.mean(positive > negative) + 0.5 * np.mean(positive == negative))


def run(path, scene_limit, views, seed):
    data = np.load(path, mmap_mode="r")
    world = data["world_pts"]
    extrinsics = data["extr"]
    intrinsics = data["intr"]
    centers = data["aabb"]
    radii = data["radius"]
    actions = data["action"]
    mover_count = data["mover_cnt"]
    n_scene = min(scene_limit, len(world)) if scene_limit else len(world)
    records = []
    for scene in range(n_scene):
        valid_scene = world[scene, 0, :, :, :, 0]
        finite_scene = np.isfinite(valid_scene)
        scene_points = world[scene, 0][finite_scene]
        scene_scale = float(np.linalg.norm(scene_points.max(0) - scene_points.min(0)))
        observed = world[scene, 1, :views]
        cameras = extrinsics[scene, :views]
        for mover in range(int(mover_count[scene])):
            center0, center1 = centers[scene, mover]
            radius = float(radii[scene, mover])
            source_all = world[scene, 0].reshape(-1, 3)
            target_all = world[scene, 1].reshape(-1, 3)
            source_mask = np.isfinite(source_all[:, 0]) & (
                np.linalg.norm(source_all - center0, axis=1) <= radius)
            target_mask = np.isfinite(target_all[:, 0]) & (
                np.linalg.norm(target_all - center1, axis=1) <= radius)
            source, target = source_all[source_mask], target_all[target_mask]
            if len(source) < 50 or len(target) < 50:
                continue
            rng = np.random.RandomState(seed + 101 * scene + mover)
            if len(source) > 600:
                source = source[rng.choice(len(source), 600, replace=False)]
            if len(target) > 600:
                target = target[rng.choice(len(target), 600, replace=False)]
            true_action = actions[scene, mover]

            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
            candidates = [("true", 0.0, true_action)]
            for dose in TRANSLATION_DOSES:
                candidate = true_action.copy()
                candidate[:3, 3] += dose * direction
                candidates.append(("translation", dose, candidate))
            for dose in ROTATION_DOSES:
                candidates.append(("rotation", dose, rotate_about(true_action, dose, center1)))

            scored = {}
            for kind, dose, candidate in candidates:
                predicted = apply(candidate, source)
                surface = chamfer(predicted, target, seed=scene + mover) / scene_scale
                free = freespace_violation(
                    predicted, observed, cameras, intrinsics, scene_scale)
                scored[(kind, dose)] = {
                    "surface": surface,
                    "free": free,
                    "combined": surface + free,
                }
            records.append(scored)
        if (scene + 1) % 10 == 0:
            print(f"  {scene + 1}/{n_scene} scenes, {len(records)} movers", flush=True)

    output = {"n_scene": n_scene, "n_mover": len(records), "views": views,
              "translation": {}, "rotation": {}}
    true = {metric: [row[("true", 0.0)][metric] for row in records]
            for metric in ("surface", "free", "combined")}
    for kind, doses in (("translation", TRANSLATION_DOSES), ("rotation", ROTATION_DOSES)):
        for dose in doses:
            output[kind][str(dose)] = {
                metric: {
                    "auroc": auc(true[metric], [row[(kind, dose)][metric] for row in records]),
                    "paired_win": paired_win(
                        true[metric], [row[(kind, dose)][metric] for row in records]),
                }
                for metric in true
            }
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", default="/root/autodl-tmp/predrep/c01/geocheck_gate0_scenes.npz")
    parser.add_argument("--scene-limit", type=int, default=60)
    parser.add_argument("--views", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260718)
    parser.add_argument("--output", default="/root/autodl-tmp/predrep/c01/v3_freespace_gate.json")
    args = parser.parse_args()
    result = run(args.scenes, args.scene_limit, args.views, args.seed)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print("Counterfactual free-space oracle gate")
    for kind in ("translation", "rotation"):
        print(kind)
        for dose, values in result[kind].items():
            unit = "m" if kind == "translation" else "deg"
            print(f"  {dose}{unit}: surface {values['surface']['auroc']:.3f}/"
                  f"{values['surface']['paired_win']:.3f}, free {values['free']['auroc']:.3f}/"
                  f"{values['free']['paired_win']:.3f}, combined "
                  f"{values['combined']['auroc']:.3f}/{values['combined']['paired_win']:.3f}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
