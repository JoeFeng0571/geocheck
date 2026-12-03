"""Deployable RGB-only real-data gate for V3 counterfactual free-space evidence.

The script is governed by PREREG_V3_DEPLOYABLE_REAL.md. It consumes SAFE start/end RGB frames,
uses frozen Pi3 and OWLv2, and never reads GT geometry, masks, cameras, or failure labels while
constructing scores. Failure labels are copied to the output for later evaluation only.
"""
import argparse
import json
import os
import re
import sys
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
sys.path.insert(0, "/root/autodl-tmp/predrep/code/Pi3")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from autodl_v3_freespace_gate import chamfer
from autodl_v3_freespace_pi3 import (
    apply_similarity,
    freespace_violation_pi3,
    ransac_similarity,
    umeyama,
)
from autodl_v3_pi3_camera_probe import fit_pixel_map


DEVICE = "cuda"
ROBOT_QUERY = "a robot arm"
SUPPORT_TASKS = {
    "pick up the lid and place it on the pot": ("lid", "pot"),
    "pick up the knife and put it on the plate": ("knife", "plate"),
    "place the green block on the yellow block": ("green block", "yellow block"),
    "put blue cup on plate": ("blue cup", "plate"),
    "put the carrot on plate": ("carrot", "plate"),
}


def parse_containment(instruction):
    text = re.sub(r"\s+", " ", str(instruction).lower().strip())
    patterns = (
        r"^pick up (?:the )?(.+?) and place it in (?:the )?(.+)$",
        r"^put (?:the )?(.+?) into (?:the )?(.+)$",
    )
    for pattern in patterns:
        match = re.match(pattern, text)
        if match:
            source = match.group(1).strip()
            target = match.group(2).strip()
            if "both " not in source and source and target:
                return source, target
    return None


def parse_support(instruction):
    text = re.sub(r"\s+", " ", str(instruction).lower().strip())
    return SUPPORT_TASKS.get(text)


def parse_contract(instruction, contract):
    if contract == "containment":
        return parse_containment(instruction)
    if contract == "support":
        return parse_support(instruction)
    raise ValueError("contract must be 'containment' or 'support'")


def fit_hw(height, width, base=294, patch=14):
    output_height = base
    output_width = max(patch, int(round(base * width / height / patch)) * patch)
    return output_height, output_width


def boxes_to_mask(boxes, image_hw, grid_hw, expansion=0.1):
    image_h, image_w = image_hw
    grid_h, grid_w = grid_hw
    mask = np.zeros((grid_h, grid_w), bool)
    for box in boxes:
        x0, y0, x1, y1 = np.asarray(box, float)
        dx, dy = expansion * (x1 - x0), expansion * (y1 - y0)
        x0, x1 = max(0.0, x0 - dx), min(float(image_w), x1 + dx)
        y0, y1 = max(0.0, y0 - dy), min(float(image_h), y1 + dy)
        gx0, gx1 = int(np.floor(x0 / image_w * grid_w)), int(np.ceil(x1 / image_w * grid_w))
        gy0, gy1 = int(np.floor(y0 / image_h * grid_h)), int(np.ceil(y1 / image_h * grid_h))
        mask[max(0, gy0):min(grid_h, gy1), max(0, gx0):min(grid_w, gx1)] = True
    return mask


def select_background_support(points0, points1, confidence0, confidence1, excluded,
                              quantile=0.30, minimum=1200):
    finite = np.isfinite(points0).all(axis=-1) & np.isfinite(points1).all(axis=-1)
    valid = finite & ~excluded
    index = np.flatnonzero(valid.reshape(-1))
    if len(index) < minimum:
        return np.zeros(valid.shape, bool)
    joint = np.minimum(confidence0, confidence1).reshape(-1)
    count = min(len(index), max(minimum, int(np.ceil(quantile * len(index)))))
    chosen = index[np.argsort(-joint[index])[:count]]
    support = np.zeros(valid.size, bool)
    support[chosen] = True
    return support.reshape(valid.shape)


def _robust_scale(source, target):
    ratio = np.sum(source * target, axis=1) / np.maximum(np.sum(source * source, axis=1), 1e-12)
    scale = float(np.median(ratio[np.isfinite(ratio)]))
    threshold = 0.03 * float(np.linalg.norm(np.nanpercentile(target, 99, axis=0) -
                                            np.nanpercentile(target, 1, axis=0)))
    for _ in range(4):
        inlier = np.linalg.norm(scale * source - target, axis=1) <= threshold
        if inlier.sum() < 20:
            break
        denominator = float(np.sum(source[inlier] ** 2))
        if denominator <= 1e-12:
            break
        scale = float(np.sum(source[inlier] * target[inlier]) / denominator)
    return scale, np.eye(3), np.zeros(3)


def _robust_scale_translation(source, target):
    inlier = np.ones(len(source), bool)
    scale, translation = 1.0, np.zeros(3)
    extent = float(np.linalg.norm(np.nanpercentile(target, 99, axis=0) -
                                  np.nanpercentile(target, 1, axis=0)))
    threshold = 0.03 * extent
    for _ in range(6):
        left, right = source[inlier], target[inlier]
        source_mean, target_mean = left.mean(0), right.mean(0)
        centered = left - source_mean
        denominator = float(np.sum(centered ** 2))
        if denominator <= 1e-12:
            break
        scale = float(np.sum(centered * (right - target_mean)) / denominator)
        translation = target_mean - scale * source_mean
        updated = np.linalg.norm(scale * source + translation - target, axis=1) <= threshold
        if updated.sum() < 20 or np.array_equal(updated, inlier):
            break
        inlier = updated
    return scale, np.eye(3), translation


def fit_deployable_weld(points1, points0, support, seed, block=16):
    """Select a frame-1-to-frame-0 weld on spatially held-out background pixels."""
    height, width = support.shape
    yy, xx = np.mgrid[:height, :width]
    anchor_blocks = ((yy // block + xx // block + seed) % 2) == 0
    anchor = support & anchor_blocks
    heldout = support & ~anchor_blocks
    if anchor.sum() < 100 or heldout.sum() < 100:
        raise ValueError("insufficient spatially held-out weld support")
    source_anchor, target_anchor = points1[anchor], points0[anchor]
    source_heldout, target_heldout = points1[heldout], points0[heldout]
    low, high = np.nanpercentile(target_heldout, [1, 99], axis=0)
    scene_scale = float(np.linalg.norm(high - low))
    if not np.isfinite(scene_scale) or scene_scale <= 1e-8:
        raise ValueError("degenerate scene extent")

    centered = target_anchor - target_anchor.mean(0)
    singular = np.linalg.svd(centered, compute_uv=False)
    rank_ratio = float(singular[-1] / max(singular[0], 1e-12))
    candidates = {
        "scale1": _robust_scale(source_anchor, target_anchor),
        "st4": _robust_scale_translation(source_anchor, target_anchor),
    }
    if rank_ratio >= 1e-4:
        candidates["sim7"] = ransac_similarity(source_anchor, target_anchor, seed, iterations=120)
    diagnostics = {}
    for name, transform in candidates.items():
        error = np.linalg.norm(
            apply_similarity(*transform, source_heldout) - target_heldout, axis=1)
        diagnostics[name] = float(np.median(error) / scene_scale)
    best = min(diagnostics.values())
    # Numerical ties should not promote a higher-DoF gauge model. The tolerance is six orders of
    # magnitude below the 2% deployment gate and is fixed before any real score is computed.
    selected = next(name for name in ("scale1", "st4", "sim7")
                    if name in diagnostics and diagnostics[name] <= best + 1e-6)
    return candidates[selected], {
        "model": selected,
        "heldout_residual": diagnostics[selected],
        "candidate_residuals": diagnostics,
        "rank_ratio": rank_ratio,
        "n_anchor": int(anchor.sum()),
        "n_heldout": int(heldout.sum()),
        "scene_scale": scene_scale,
    }


def fit_dominant_plane(points, scene_scale, seed, iterations=200):
    points = np.asarray(points, float)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 100:
        raise ValueError("insufficient plane support")
    rng = np.random.RandomState(seed)
    if len(points) > 3000:
        points = points[rng.choice(len(points), 3000, replace=False)]
    threshold = 0.01 * scene_scale
    best = None
    for _ in range(iterations):
        sample = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = np.linalg.norm(normal)
        if norm <= 1e-10:
            continue
        normal /= norm
        distance = np.abs((points - sample[0]) @ normal)
        inlier = distance <= threshold
        if best is None or inlier.sum() > best.sum():
            best = inlier
    if best is None or best.sum() < max(100, int(0.1 * len(points))):
        raise ValueError("dominant plane has insufficient consensus")
    inliers = points[best]
    origin = inliers.mean(0)
    _, singular, right_t = np.linalg.svd(inliers - origin, full_matrices=False)
    normal = right_t[-1]
    residual = float(np.median(np.abs((inliers - origin) @ normal)) / scene_scale)
    planarity = float(singular[-1] / max(singular[1], 1e-12))
    return origin, normal, {
        "plane_inliers": int(len(inliers)),
        "plane_inlier_fraction": float(len(inliers) / len(points)),
        "plane_residual": residual,
        "plane_planarity": planarity,
    }


def support_candidate(source, target, plane_origin, plane_normal):
    source, target = np.asarray(source, float), np.asarray(target, float)
    normal = np.asarray(plane_normal, float)
    normal /= np.linalg.norm(normal)
    object_offset = 0.5 * (source.mean(0) + target.mean(0)) - plane_origin
    if object_offset @ normal < 0.0:
        normal = -normal
    center_delta = target.mean(0) - source.mean(0)
    tangent_delta = center_delta - normal * (center_delta @ normal)
    translated = source + tangent_delta
    target_top = float(np.quantile(target @ normal, 0.9))
    source_bottom = float(np.quantile(translated @ normal, 0.1))
    return translated + normal * (target_top - source_bottom), normal


def support_relation_features(source_actual, target, plane_normal, scene_scale):
    source_actual = np.asarray(source_actual, float)
    target = np.asarray(target, float)
    normal = np.asarray(plane_normal, float)
    normal /= np.linalg.norm(normal)
    source_height = source_actual @ normal
    target_height = target @ normal
    contact_signed = float(np.quantile(source_height, 0.1) -
                           np.quantile(target_height, 0.9))

    source_center, target_center = source_actual.mean(0), target.mean(0)
    source_centered = source_actual - source_center
    target_centered = target - target_center
    source_tangent = source_centered - np.outer(source_centered @ normal, normal)
    target_tangent = target_centered - np.outer(target_centered @ normal, normal)
    center_delta = source_center - target_center
    center_tangent = center_delta - normal * (center_delta @ normal)
    source_radius = float(np.quantile(np.linalg.norm(source_tangent, axis=1), 0.9))
    target_radius = float(np.quantile(np.linalg.norm(target_tangent, axis=1), 0.9))
    lateral_offset = float(np.linalg.norm(center_tangent))
    overhang = max(lateral_offset + source_radius - target_radius, 0.0)
    return {
        "contact_gap": abs(contact_signed) / scene_scale,
        "contact_signed": contact_signed / scene_scale,
        "overhang": overhang / scene_scale,
        "lateral_offset": lateral_offset / scene_scale,
        "source_radius": source_radius / scene_scale,
        "target_radius": target_radius / scene_scale,
    }


def points_in_box(points, confidence, box, image_hw, count=200, minimum=30):
    image_h, image_w = image_hw
    height, width = points.shape[:2]
    x0, y0, x1, y1 = np.asarray(box, float)
    gx0, gx1 = int(np.floor(x0 / image_w * width)), int(np.ceil(x1 / image_w * width))
    gy0, gy1 = int(np.floor(y0 / image_h * height)), int(np.ceil(y1 / image_h * height))
    gx0, gx1 = max(0, gx0), min(width, gx1)
    gy0, gy1 = max(0, gy0), min(height, gy1)
    if gx1 - gx0 < 2 or gy1 - gy0 < 2:
        return None
    subset = points[gy0:gy1, gx0:gx1].reshape(-1, 3)
    conf = confidence[gy0:gy1, gx0:gx1].reshape(-1)
    finite = np.isfinite(subset).all(axis=1) & np.isfinite(conf)
    index = np.flatnonzero(finite)
    if len(index) < minimum:
        return None
    chosen = index[np.argsort(-conf[index])[:min(count, len(index))]]
    return subset[chosen]


@torch.no_grad()
def reconstruct(model, image, output_hw):
    tensor = torch.from_numpy(np.array(image, copy=True)).float().permute(2, 0, 1)[None].div(255.0)
    tensor = F.interpolate(tensor, output_hw, mode="bilinear", align_corners=False).to(DEVICE)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        result = model(tensor[None])
    return {
        "points": result["points"][0, 0].float().cpu().numpy(),
        "local_points": result["local_points"][0, 0].float().cpu().numpy(),
        "camera_pose": result["camera_poses"][0, 0].float().cpu().numpy(),
        "confidence": torch.sigmoid(result["conf"][0, 0, ..., 0]).float().cpu().numpy(),
    }


def resolve_path(root, path):
    normalized = path.replace("\\", "/")
    if "records/" in normalized:
        normalized = normalized[normalized.index("records/"):]
    return os.path.join(root, *normalized.split("/"))


def postprocess_detections(processor, prediction, target_sizes, queries):
    """Normalize old and new Transformers OWLv2 post-processing APIs."""
    if hasattr(processor, "post_process_object_detection"):
        result = processor.post_process_object_detection(
            prediction, threshold=0.0, target_sizes=target_sizes)[0]
    else:
        result = processor.post_process_grounded_object_detection(
            prediction, threshold=0.0, target_sizes=target_sizes,
            text_labels=[queries])[0]
    if "text_labels" in result:
        labels = list(result["text_labels"])
    else:
        labels = [queries[int(index)] for index in result["labels"].cpu().numpy()]
    return (result["boxes"].cpu().numpy(), result["scores"].cpu().numpy(), labels)


def run(args):
    from pi3.models.pi3 import Pi3
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    records = [json.loads(line) for line in open(
        os.path.join(args.root, "metadata_execution.jsonl"), encoding="utf-8")]
    records = [row for row in records
               if parse_contract(row.get("task_instruction"), args.contract)]
    if args.limit:
        records = records[:args.limit]
    model = Pi3.from_pretrained("yyfz233/Pi3").to(DEVICE).eval()
    processor = Owlv2Processor.from_pretrained("google/owlv2-large-patch14-ensemble")
    detector = Owlv2ForObjectDetection.from_pretrained(
        "google/owlv2-large-patch14-ensemble").to(DEVICE).eval()

    def detect(image, queries):
        pil = Image.fromarray(image)
        inputs = processor(text=[queries], images=pil, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            prediction = detector(**inputs)
        sizes = torch.tensor([[pil.height, pil.width]], device=DEVICE)
        boxes, scores, labels = postprocess_detections(
            processor, prediction, sizes, queries)
        best = {}
        for box, score, query in zip(boxes, scores, labels):
            if query not in best or score > best[query][1]:
                best[query] = (box, float(score))
        return best

    rows, abstentions, abstained_rows = [], {}, []
    start_time = time.time()

    def abstain(reason, record):
        abstentions[reason] = abstentions.get(reason, 0) + 1
        abstained_rows.append({
            "dataset": args.name,
            "session": record["taskvar"],
            "task": record["task_instruction"],
            "reward": int(record["reward"]),
            "reason": reason,
        })

    for index, record in enumerate(records):
        parsed = parse_contract(record.get("task_instruction"), args.contract)
        source_name, target_name = parsed
        images = record["images"]
        half = len(images) // 2
        start_path = resolve_path(args.root, images[0])
        end_path = resolve_path(args.root, images[half])
        if not os.path.exists(start_path) or not os.path.exists(end_path):
            abstain("missing_image", record)
            continue
        image0 = np.asarray(Image.open(start_path).convert("RGB"))
        image1 = np.asarray(Image.open(end_path).convert("RGB"))
        if image0.shape != image1.shape:
            abstain("image_shape_mismatch", record)
            continue
        image_hw = image0.shape[:2]
        output_hw = fit_hw(*image_hw, base=args.base)
        source_query, target_query = "a " + source_name, "a " + target_name
        detected0 = detect(image0, [source_query, target_query, ROBOT_QUERY])
        detected1 = detect(image1, [source_query, ROBOT_QUERY])
        required = ((detected0, source_query), (detected0, target_query),
                    (detected1, source_query))
        if any(query not in found or found[query][1] < args.detector_threshold
               for found, query in required):
            abstain("required_detection", record)
            continue

        reconstruction0 = reconstruct(model, image0, output_hw)
        reconstruction1 = reconstruct(model, image1, output_hw)
        excluded_boxes = [detected0[source_query][0], detected1[source_query][0]]
        for found in (detected0, detected1):
            if ROBOT_QUERY in found and found[ROBOT_QUERY][1] >= args.detector_threshold:
                excluded_boxes.append(found[ROBOT_QUERY][0])
        excluded = boxes_to_mask(excluded_boxes, image_hw, output_hw, expansion=0.1)
        support = select_background_support(
            reconstruction0["points"], reconstruction1["points"],
            reconstruction0["confidence"], reconstruction1["confidence"], excluded,
            quantile=args.weld_quantile, minimum=args.weld_minimum)
        if support.sum() < args.weld_minimum:
            abstain("insufficient_background", record)
            continue
        try:
            transform, weld = fit_deployable_weld(
                reconstruction1["points"], reconstruction0["points"], support,
                seed=args.seed + index)
        except (ValueError, np.linalg.LinAlgError):
            abstain("weld_fit_failure", record)
            continue
        if weld["heldout_residual"] > args.weld_gate:
            abstain("weld_quality", record)
            continue
        welded1 = apply_similarity(
            *transform, reconstruction1["points"].reshape(-1, 3)).reshape(
                reconstruction1["points"].shape)
        source0 = points_in_box(
            reconstruction0["points"], reconstruction0["confidence"],
            detected0[source_query][0], image_hw, count=args.box_points)
        source1 = points_in_box(
            welded1, reconstruction1["confidence"], detected1[source_query][0],
            image_hw, count=args.box_points)
        target0 = points_in_box(
            reconstruction0["points"], reconstruction0["confidence"],
            detected0[target_query][0], image_hw, count=args.box_points)
        if source0 is None or source1 is None or target0 is None:
            abstain("insufficient_object_points", record)
            continue

        scene_scale = weld["scene_scale"]
        plane_diagnostics = {}
        relation = {}
        if args.contract == "containment":
            candidate = source0 + (target0.mean(0) - source0.mean(0))
        else:
            yy = np.arange(output_hw[0])[:, None]
            lower_support = support & (yy >= 0.35 * output_hw[0])
            try:
                plane_origin, plane_normal, plane_diagnostics = fit_dominant_plane(
                    reconstruction0["points"][lower_support], scene_scale,
                    seed=args.seed + index)
                candidate, support_normal = support_candidate(
                    source0, target0, plane_origin, plane_normal)
                relation = support_relation_features(
                    source1, target0, support_normal, scene_scale)
            except (ValueError, np.linalg.LinAlgError):
                abstain("support_plane_failure", record)
                continue
        centroid = float(np.linalg.norm(candidate.mean(0) - source1.mean(0)) / scene_scale)
        surface = float(chamfer(candidate, source1, cap=500, seed=args.seed + index) /
                        scene_scale)
        mapping, reprojection = fit_pixel_map(
            reconstruction1["local_points"], seed=args.seed + index)
        free, free_diagnostics = freespace_violation_pi3(
            candidate, reconstruction1["local_points"][None],
            reconstruction1["camera_pose"][None], [mapping], transform, scene_scale,
            tolerance_fraction=args.ray_tolerance, return_diagnostics=True)
        if not np.isfinite(free):
            abstain("no_valid_free_space_rays", record)
            continue
        rows.append({
            "index": index,
            "dataset": args.name,
            "session": record["taskvar"],
            "task": record["task_instruction"],
            "source": source_name,
            "target": target_name,
            "reward": int(record["reward"]),
            "scores": {"centroid": centroid, "surface": surface, "free": float(free)},
            "relation": relation,
            "quality": {
                **weld,
                "det_source": float(min(detected0[source_query][1],
                                        detected1[source_query][1])),
                "det_target": float(detected0[target_query][1]),
                "n_source0": int(len(source0)),
                "n_source1": int(len(source1)),
                "n_target0": int(len(target0)),
                "camera_reprojection_p95": reprojection["p95_px"],
                **{f"free_{key}": value for key, value in free_diagnostics.items()},
                **plane_diagnostics,
            },
        })
        print(f"{index + 1}/{len(records)} kept={len(rows)} abstain={sum(abstentions.values())} "
              f"elapsed={time.time() - start_time:.1f}s", flush=True)

    return {
        "protocol": {
            "preregistration": ("PREREG_V3_VISIBLE_SUPPORT_REAL.md"
                                if args.contract == "support" else
                                "PREREG_V3_DEPLOYABLE_REAL.md"),
            "dataset": args.name,
            "contract": args.contract,
            "input_count": len(records),
            "detector_threshold": args.detector_threshold,
            "weld_quantile": args.weld_quantile,
            "weld_minimum": args.weld_minimum,
            "weld_gate": args.weld_gate,
            "box_points": args.box_points,
            "ray_tolerance": args.ray_tolerance,
            "failure_labels_used_for_scoring": False,
        },
        "rows": rows,
        "abstentions": abstentions,
        "abstained_rows": abstained_rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--contract", choices=("containment", "support"),
                        default="containment")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--base", type=int, default=294)
    parser.add_argument("--detector-threshold", type=float, default=0.04)
    parser.add_argument("--weld-quantile", type=float, default=0.30)
    parser.add_argument("--weld-minimum", type=int, default=1200)
    parser.add_argument("--weld-gate", type=float, default=0.02)
    parser.add_argument("--box-points", type=int, default=200)
    parser.add_argument("--ray-tolerance", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=20260718)
    args = parser.parse_args()
    result = run(args)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(f"wrote {args.output}: {len(result['rows'])} rows; {result['abstentions']}")


if __name__ == "__main__":
    main()
