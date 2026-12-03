"""RGB-only deprivileged arm of the T-LESS boundary test (PROTOCOL_TLESS_RGBONLY_20261025.md).

Stages (run separately, in order):
  --stage masks     regenerate SAM2 masks with the frozen SAM2 machinery (tless_sam2_arm.stage_masks)
  --stage geometry  Pi3 point maps + relative pose and a Depth-Anything-V2 metric scale, per pair
  --stage score     score arms A, S, E, B, C, D through the frozen readouts
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_dexycb_boundary as rdb  # noqa: E402
import run_tless_boundary as rtb  # noqa: E402

NATIVE = (720, 540)          # (width, height)
PI3_INPUT = (518, 392)
ARMS = ("A", "S", "E", "B", "C", "D")
ARM_SOURCES = {  # depth, camera, mask
    "A": ("sensor", "gt", "gt"), "S": ("sensor", "gt", "sam2"), "E": ("sensor", "pi3", "gt"),
    "B": ("pi3", "gt", "gt"), "C": ("pi3", "pi3", "gt"), "D": ("pi3", "pi3", "sam2")}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def frozen_pairs(frozen_path):
    payload = json.loads(Path(frozen_path).read_text(encoding="utf-8"))
    pairs = []
    for scene in payload["scenes"]:
        for record in scene["pairs"]:
            if record.get("qualified"):
                pairs.append({"scene_id": int(scene["scene_id"]),
                              "pair": [int(v) for v in record["pair"]],
                              "object_id": int(record["object_id"]),
                              "gt_indices": [int(v) for v in record["gt_indices"]],
                              "excluded_candidates": [item["candidate"] for item in
                                                      record.get("excluded_candidates", [])]})
    return pairs


def pair_key(record):
    return f"s{record['scene_id']:02d}_{record['pair'][0]}_{record['pair'][1]}"


# ---------------------------------------------------------------- masks

def stage_masks(root, frozen, masks_dir, sam_repo, sam_checkpoint):
    import tless_sam2_precheck as precheck
    import tless_sam2_arm as arm

    def verify(repo, checkpoint):
        # the box has no git; the source tree is the codeload archive of the frozen commit
        if Path(checkpoint).stat().st_size != precheck.EXPECTED_SAM2_CHECKPOINT_BYTES:
            raise RuntimeError("SAM2 checkpoint size mismatch")
        if sha256(checkpoint) != precheck.EXPECTED_SAM2_CHECKPOINT_SHA256:
            raise RuntimeError("SAM2 checkpoint hash mismatch")
        if not (Path(repo) / "sam2" / precheck.EXPECTED_SAM2_CONFIG).is_file() and \
                not (Path(repo) / precheck.EXPECTED_SAM2_CONFIG).is_file():
            raise RuntimeError("frozen SAM2 configuration is missing")

    precheck.verify_sam2 = verify
    empty = Path(masks_dir) / "_no_precheck"
    empty.mkdir(parents=True, exist_ok=True)
    (empty / "precheck.json").write_text('{"records": []}', encoding="utf-8")
    payload = arm.stage_masks(root, frozen, masks_dir, empty, sam_repo, sam_checkpoint)
    (Path(masks_dir) / "masks_manifest.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------- geometry

def stage_geometry(root, frozen, geometry_dir, pi3_repo, pi3_weights, dav2_weights):
    import torch
    sys.path.insert(0, str(pi3_repo))
    from pi3.models.pi3 import Pi3
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    from tless_sam2_precheck import read_rgb

    pi3 = Pi3.from_pretrained(str(pi3_weights)).to("cuda").eval()
    processor = AutoImageProcessor.from_pretrained(str(dav2_weights))
    dav2 = AutoModelForDepthEstimation.from_pretrained(str(dav2_weights)).to("cuda").eval()
    geometry_dir = Path(geometry_dir)
    geometry_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for record in frozen_pairs(frozen):
        scene = Path(root) / "test_primesense" / f"{record['scene_id']:06d}"
        first, second = record["pair"]
        images = [read_rgb(scene / "rgb" / f"{i:06d}.png") for i in (first, second)]
        if images[0].shape[:2] != (NATIVE[1], NATIVE[0]):
            raise ValueError(f"unexpected resolution {images[0].shape}")
        small = np.stack([cv2.resize(im, PI3_INPUT, interpolation=cv2.INTER_AREA) for im in images])
        with torch.no_grad():
            tensor = torch.from_numpy(small).float().permute(0, 3, 1, 2).div(255.0).cuda()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                result = pi3(tensor[None])
            local = result["local_points"][0].float().cpu().numpy()
            poses = result["camera_poses"][0].float().cpu().numpy()
            inputs = processor(images=images[0], return_tensors="pt").to("cuda")
            depth = dav2(**inputs).predicted_depth
            depth = torch.nn.functional.interpolate(depth[:, None], size=(NATIVE[1], NATIVE[0]),
                                                    mode="bicubic", align_corners=False)
            depth = depth[0, 0].float().cpu().numpy()
        maps = [cv2.resize(local[v], NATIVE, interpolation=cv2.INTER_LINEAR) for v in range(2)]
        z0 = maps[0][..., 2]
        valid = np.isfinite(z0) & (z0 > 0) & np.isfinite(depth) & (depth > 0)
        scale = float(np.median(depth[valid] / z0[valid]))
        relative = np.linalg.inv(poses[1].astype(float)) @ poses[0].astype(float)
        np.savez_compressed(geometry_dir / f"{pair_key(record)}.npz", map0=maps[0].astype(np.float32),
                            map1=maps[1].astype(np.float32), relative=relative,
                            dav2_depth0=depth.astype(np.float32), scale=scale)
        records.append({"key": pair_key(record), "scale_dav2": scale})
        print(pair_key(record), f"s={scale:.4f}", flush=True)
    return {"schema": "tless_rgbonly_geometry_v1", "records": records}


# ---------------------------------------------------------------- score

def map_backproject(points_map, mask, seed, cap, minimum):
    """rtb.backproject with a camera-frame point map in place of depth + intrinsics."""
    z = points_map[..., 2]
    valid = (np.asarray(mask, bool) & np.isfinite(points_map).all(-1)
             & (z >= rtb.DEPTH_RANGE[0]) & (z <= rtb.DEPTH_RANGE[1]))
    points = points_map[valid].astype(float)
    raw_count = len(points)
    if raw_count < minimum:
        return None
    if len(points) > cap:
        index = np.random.RandomState(seed).choice(len(points), cap, replace=False)
        points = points[np.sort(index)]
    return points, int(raw_count)


def score_generic(record, sources, weld, mask0, mask1):
    """The frozen process_pair flow; `sources` are per-frame (mask, seed, cap, min) -> cloud."""
    scene_id, object_id = record["scene_id"], record["object_id"]
    first, second = record["pair"]
    backgrounds = []
    for source, image_id, mask in ((sources[0], first, mask0), (sources[1], second, mask1)):
        loaded = source(~mask, rdb.stable_seed("tless-background", scene_id, image_id),
                        rtb.BACKGROUND_CAP, rtb.BACKGROUND_MIN_POINTS)
        if loaded is None:
            return {"abstained": True, "reason": "insufficient_background_support"}
        backgrounds.append(loaded)
    background_residual = rdb.dense_score(rdb.apply_transform(weld, backgrounds[0][0]),
                                          backgrounds[1][0])
    clouds, raw_counts = {}, None
    for cap in rtb.TARGET_CAPS:
        pair_clouds = []
        for source, image_id, mask in ((sources[0], first, mask0), (sources[1], second, mask1)):
            loaded = source(mask, rdb.stable_seed("tless-target", scene_id, image_id, object_id, cap),
                            cap, rtb.TARGET_MIN_POINTS)
            if loaded is None:
                pair_clouds = []
                break
            pair_clouds.append(loaded)
        if pair_clouds:
            clouds[cap] = [item[0] for item in pair_clouds]
            if cap == 600:
                raw_counts = [item[1] for item in pair_clouds]
    if 600 not in clouds:
        return {"abstained": True, "reason": "insufficient_target_support",
                "background_residual": background_residual}
    true_predictions = {cap: rdb.apply_transform(weld, pc[0]) for cap, pc in clouds.items()}
    center = true_predictions[600].mean(0)
    refit = rdb.quotient_refit_residual(*clouds[600])
    candidates = sorted(rtb.candidate_deltas(center),
                        key=lambda item: rdb.stable_hash("tless-candidate", scene_id, first, item[0]))
    rows = []
    for name, task, delta in candidates:
        if name in record["excluded_candidates"]:
            continue
        row = {"sequence": f"{scene_id:06d}", "scene_id": scene_id, "pair": [first, second],
               "object_id": object_id, "candidate": name, "task": task, "scores": {}}
        for cap, pc in clouds.items():
            observed, true_predicted = pc[1], true_predictions[cap]
            wrong_predicted = rdb.apply_transform(delta, true_predicted)
            true_scores = rdb.method_scores(true_predicted, observed)
            wrong_scores = rdb.method_scores(wrong_predicted, observed)
            for method in ("centroid", "covariance", "dense", "directed"):
                row["scores"][f"{method}_{cap}"] = {"reference": true_scores[method],
                                                    "opposed": wrong_scores[method]}
        key = "centroid_600" if task == "translation" else "covariance_600"
        row["scores"]["task_heuristic"] = dict(row["scores"][key])
        row["scores"]["candidate_refit"] = {"reference": refit, "opposed": refit}
        rows.append(row)
    return {"abstained": False, "background_residual": background_residual,
            "target_raw_counts": raw_counts, "rows": rows}


def rotation_error_deg(a, b):
    cos = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def stage_score(root, frozen, masks_dir, geometry_dir, arms):
    sam_ready = {}
    if any(ARM_SOURCES[arm][2] == "sam2" for arm in arms):
        masks_manifest = json.loads((Path(masks_dir) / "masks_manifest.json")
                                    .read_text(encoding="utf-8"))
        sam_ready = {(r["scene_id"], tuple(r["pair"])): r.get("pair_ready", False)
                     for r in masks_manifest["records"]}
    rows_by_arm = {arm: [] for arm in arms}
    pair_records = []
    for record in frozen_pairs(frozen):
        scene = Path(root) / "test_primesense" / f"{record['scene_id']:06d}"
        first, second = record["pair"]
        cameras = json.loads((scene / "scene_camera.json").read_text(encoding="utf-8"))
        camera0, camera1 = cameras[str(first)], cameras[str(second)]
        depth = [rtb.read_png(scene / "depth" / f"{i:06d}.png") for i in (first, second)]
        gt_masks = [rtb.target_mask(scene, i, g) for i, g in zip(record["pair"], record["gt_indices"])]
        gt_weld = rtb.camera_matrix(camera1) @ np.linalg.inv(rtb.camera_matrix(camera0))
        entry = {"key": pair_key(record), "scene_id": record["scene_id"], "pair": record["pair"],
                 "arms": {}}
        if geometry_dir is not None:
            geometry = np.load(Path(geometry_dir) / f"{pair_key(record)}.npz")
            maps = [geometry["map0"].astype(float), geometry["map1"].astype(float)]
            s_dav2 = float(geometry["scale"])
            sensor_z0 = np.asarray(depth[0], float) * float(camera0["depth_scale"]) / 1000.0
            z0 = maps[0][..., 2]
            valid = (sensor_z0 > 0) & np.isfinite(z0) & (z0 > 0)
            s_sensor = float(np.median(sensor_z0[valid] / z0[valid]))

            def pi3_weld(scale):
                weld = np.array(geometry["relative"], float)
                weld[:3, 3] *= scale
                return weld

            target_valid = gt_masks[0] & valid
            entry.update({
                "scale_dav2": s_dav2, "scale_sensor": s_sensor,
                "scale_ratio_dav2_over_sensor": s_dav2 / s_sensor,
                "pose_rot_err_deg": rotation_error_deg(pi3_weld(s_dav2), gt_weld),
                "pose_trans_err_cm_dav2": float(100 * np.linalg.norm(pi3_weld(s_dav2)[:3, 3]
                                                                    - gt_weld[:3, 3])),
                "pose_trans_err_cm_sensor_scale": float(100 * np.linalg.norm(
                    pi3_weld(s_sensor)[:3, 3] - gt_weld[:3, 3])),
                "gt_baseline_cm": float(100 * np.linalg.norm(gt_weld[:3, 3])),
                "target_depth_absrel_dav2": float(np.median(np.abs(
                    s_dav2 * z0[target_valid] - sensor_z0[target_valid]) / sensor_z0[target_valid]))
                if target_valid.any() else None})
        sam = None
        if sam_ready.get((record["scene_id"], tuple(record["pair"]))):
            loaded = np.load(Path(masks_dir) / f"{pair_key(record)}.npz")
            sam = [loaded["first"].astype(bool), loaded["second"].astype(bool)]
        for arm in arms:
            depth_source, camera_source, mask_source = ARM_SOURCES[arm]
            if mask_source == "sam2" and sam is None:
                entry["arms"][arm] = {"abstained": True, "reason": "sam2_mask_unavailable"}
                continue
            masks = sam if mask_source == "sam2" else gt_masks
            if depth_source == "sensor":
                sources = [lambda m, seed, cap, mn, d=d, c=c: rtb.backproject(d, m, c, seed, cap, mn)
                           for d, c in ((depth[0], camera0), (depth[1], camera1))]
            else:
                sources = [lambda m, seed, cap, mn, p=p: map_backproject(p, m, seed, cap, mn)
                           for p in (s_dav2 * maps[0], s_dav2 * maps[1])]
            if camera_source == "gt":
                weld = gt_weld
            else:
                weld = pi3_weld(s_sensor if depth_source == "sensor" else s_dav2)
            outcome = score_generic(record, sources, weld, masks[0], masks[1])
            entry["arms"][arm] = {k: v for k, v in outcome.items() if k != "rows"}
            if not outcome["abstained"]:
                for row in outcome["rows"]:
                    row["variant"] = arm
                rows_by_arm[arm].extend(outcome["rows"])
        pair_records.append(entry)
        print(entry["key"], {a: ("abst" if v["abstained"] else len(rows_by_arm[a]))
                             for a, v in entry["arms"].items()}, flush=True)
    return {"schema": "tless_rgbonly_arm_v1", "pair_records": pair_records,
            "rows_by_variant": rows_by_arm,
            "row_counts": {arm: len(rows) for arm, rows in rows_by_arm.items()},
            "runner_sha256": sha256(Path(__file__))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("masks", "geometry", "score"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--masks-dir", type=Path)
    parser.add_argument("--geometry-dir", type=Path)
    parser.add_argument("--sam-repo", type=Path)
    parser.add_argument("--sam-checkpoint", type=Path)
    parser.add_argument("--pi3-repo", type=Path)
    parser.add_argument("--pi3-weights", type=Path)
    parser.add_argument("--dav2-weights", type=Path)
    parser.add_argument("--arms", default=",".join(ARMS),
                        help="without --geometry-dir only sensor-depth / GT-camera arms (A, S) can run")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "masks":
        payload = stage_masks(args.root, args.frozen, args.masks_dir, args.sam_repo, args.sam_checkpoint)
    elif args.stage == "geometry":
        payload = stage_geometry(args.root, args.frozen, args.geometry_dir, args.pi3_repo,
                                 args.pi3_weights, args.dav2_weights)
    else:
        payload = stage_score(args.root, args.frozen, args.masks_dir, args.geometry_dir,
                              args.arms.split(","))
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("wrote", args.output)


if __name__ == "__main__":
    main()
