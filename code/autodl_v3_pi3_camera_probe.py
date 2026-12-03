"""Can Pi3's own outputs provide the camera map needed by the free-space certificate?"""
import argparse
import json
import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
sys.path.insert(0, "/root/autodl-tmp/predrep/code/Pi3")

import numpy as np
import torch


def fit_pixel_map(local_points, seed=0):
    """Fit a held-out affine map from Pi3 local ray coordinates to pixels."""
    height, width = local_points.shape[:2]
    yy, xx = np.mgrid[:height, :width]
    z = local_points[..., 2]
    valid = np.isfinite(local_points).all(axis=-1) & (z > 1e-8)
    ray = np.stack([
        local_points[..., 0] / np.maximum(z, 1e-12),
        local_points[..., 1] / np.maximum(z, 1e-12),
        np.ones_like(z),
    ], axis=-1)[valid]
    pixels = np.stack([xx, yy], axis=-1)[valid].astype(float)
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(ray))
    cut = int(0.8 * len(order))
    train, test = order[:cut], order[cut:]
    mapping, _, _, _ = np.linalg.lstsq(ray[train], pixels[train], rcond=None)
    predicted = ray[test] @ mapping
    error = np.linalg.norm(predicted - pixels[test], axis=1)
    return mapping, {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "median_px": float(np.median(error)),
        "p90_px": float(np.quantile(error, 0.9)),
        "p95_px": float(np.quantile(error, 0.95)),
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", default="/root/autodl-tmp/predrep/c01/geocheck_gate0_scenes.npz")
    parser.add_argument("--scene-limit", type=int, default=8)
    parser.add_argument("--output", default="/root/autodl-tmp/predrep/c01/v3_pi3_camera_probe.json")
    args = parser.parse_args()
    from pi3.models.pi3 import Pi3

    model = Pi3.from_pretrained("yyfz233/Pi3").to("cuda").eval()
    data = np.load(args.scenes, mmap_mode="r")
    images = data["images"]
    rows = []
    for scene in range(min(args.scene_limit, len(images))):
        tensor = torch.from_numpy(images[scene, 1]).float().permute(0, 3, 1, 2).div(255.0).cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            result = model(tensor[None])
        local = result["local_points"][0].float().cpu().numpy()
        camera = result["camera_poses"][0].float().cpu().numpy()
        joint = result["points"][0].float().cpu().numpy()
        for view in range(len(local)):
            mapping, stats = fit_pixel_map(local[view], seed=100 * scene + view)
            homogeneous = np.concatenate(
                [local[view], np.ones((*local[view].shape[:2], 1))], axis=-1)
            reconstructed = np.einsum("ij,hwj->hwi", camera[view], homogeneous)[..., :3]
            consistency = np.linalg.norm(reconstructed - joint[view], axis=-1)
            rows.append({
                "scene": scene,
                "view": view,
                "mapping": mapping.tolist(),
                **stats,
                "point_transform_max": float(np.max(consistency)),
            })
        print(f"  {scene + 1}/{args.scene_limit} scenes", flush=True)
    summary = {
        "n_view": len(rows),
        "median_reprojection_px": float(np.median([row["median_px"] for row in rows])),
        "p95_reprojection_px": float(np.quantile([row["p95_px"] for row in rows], 0.95)),
        "max_point_transform_error": float(max(row["point_transform_max"] for row in rows)),
        "pass": bool(np.quantile([row["p95_px"] for row in rows], 0.95) <= 3.0),
    }
    output = {"summary": summary, "per_view": rows}
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
