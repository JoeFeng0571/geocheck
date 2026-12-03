"""SAM2 arm of the T-LESS mask-deprivileged sensitivity analysis (protocol v1.2).

Two stages, run separately so the ordering discipline is auditable:

  --stage masks   SAM2 generation (frame 0) + propagation (frame 1) for every frozen
                  qualified pair. Pre-check pairs (scenes 1/10/20) reuse the pre-check
                  npz verbatim (the machinery is deterministic; reuse guarantees
                  consistency). No score is produced.
  --stage score   Depth backprojection and scoring through the frozen code paths of
                  `run_tless_boundary.py` / `run_dexycb_boundary.py`, with the target
                  mask source as the single changed variable. Runs only after the
                  same-session GT byte-replication (protocol section 4 control 1) has
                  been confirmed; the caller asserts this with --control1-confirmed.

Single-variable discipline (Amendment 1):
  - population: the frozen qualified pairs only, read from the frozen artifact;
  - candidate set: frozen per-pair names and exclusions reused verbatim; rotation
    deltas recomputed through the same `candidate_deltas(center)` code path, where
    `center` is the SAM2-region cloud centroid (the frozen line applied to the new mask);
  - seeds: identical `stable_seed` calls, including the frozen record's object_id as a
    seed component (metadata passthrough from the already-public frozen artifact; no GT
    field is read from the dataset at scoring time);
  - abstention: the frozen runner's own support rules (raw target points < 200 at either
    endpoint, background < 2,000), plus SAM2 generation/propagation failure;
  - background weld-residual is computed and reported as a diagnostic; it does not
    re-qualify the frozen population;
  - mask variants raw/erode3/dilate3 (protocol section 4.4) score in one pass.

GT `mask_visib` is never opened here; the region-identity audit is a separate
post-score step.
"""

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion


MASK_VARIANTS = ("raw", "erode3", "dilate3")


def load_frozen_pairs(frozen_path):
    payload = json.loads(Path(frozen_path).read_text(encoding="utf-8"))
    if payload.get("schema") != "tless_external_boundary_v1":
        raise ValueError("unexpected frozen artifact schema")
    pairs = []
    for scene in payload["scenes"]:
        for record in scene["pairs"]:
            if record.get("qualified"):
                pairs.append({
                    "scene_id": int(scene["scene_id"]),
                    "pair": [int(record["pair"][0]), int(record["pair"][1])],
                    "object_id": int(record["object_id"]),
                    "excluded_candidates": [item["candidate"]
                                            for item in record.get("excluded_candidates", [])],
                })
    return pairs


def mask_path(masks_dir, scene_id, first, second):
    return Path(masks_dir) / f"s{scene_id:02d}_{first}_{second}.npz"


def stage_masks(root, frozen, masks_dir, precheck_dir, sam_repo, sam_checkpoint):
    from tless_sam2_precheck import (load_sam2_image, load_sam2_video, propagate_mask,
                                     read_rgb, select_automatic_proposal, verify_sam2)
    verify_sam2(sam_repo, sam_checkpoint)
    masks_dir = Path(masks_dir)
    masks_dir.mkdir(parents=True, exist_ok=True)
    pairs = load_frozen_pairs(frozen)
    records, pending = [], []
    precheck = json.loads((Path(precheck_dir) / "precheck.json").read_text(encoding="utf-8"))
    precheck_records = {(r["scene_id"], tuple(r["pair"])): r for r in precheck["records"]}

    for pair in pairs:
        key = (pair["scene_id"], tuple(pair["pair"]))
        record = dict(pair)
        if key in precheck_records:
            source = precheck_records[key]
            existing = mask_path(precheck_dir, pair["scene_id"], *pair["pair"])
            if source.get("generation_ready") and source.get("survives") and existing.is_file():
                target = mask_path(masks_dir, pair["scene_id"], *pair["pair"])
                target.write_bytes(existing.read_bytes())
                record.update({"pair_ready": True, "source": "precheck_reuse",
                               "selection": source.get("selection")})
            else:
                record.update({"pair_ready": False, "source": "precheck_reuse",
                               "reason": source.get("reason",
                                                    "precheck_propagation_failure")})
            records.append(record)
        else:
            pending.append(record)

    generator = load_sam2_image(sam_checkpoint, sam_repo)
    for record in pending:
        scene_dir = Path(root) / "test_primesense" / f"{record['scene_id']:06d}"
        first, second = record["pair"]
        try:
            image = read_rgb(scene_dir / "rgb" / f"{first:06d}.png")
            proposals = generator.generate(image)
            mask0, selection = select_automatic_proposal(proposals, image.shape)
            record.update({"generation_ready": True, "selection": selection})
            np.savez_compressed(mask_path(masks_dir, record["scene_id"], first, second)
                                .with_suffix(".first.npz"), first=mask0)
        except Exception as error:
            record.update({"generation_ready": False, "pair_ready": False,
                           "reason": f"proposal:{type(error).__name__}:{error}"})
    del generator
    gc.collect()
    import torch
    torch.cuda.empty_cache()

    predictor = load_sam2_video(sam_checkpoint, sam_repo)
    for record in pending:
        if not record.get("generation_ready"):
            continue
        scene_dir = Path(root) / "test_primesense" / f"{record['scene_id']:06d}"
        first, second = record["pair"]
        partial = mask_path(masks_dir, record["scene_id"], first, second).with_suffix(".first.npz")
        try:
            frame0 = read_rgb(scene_dir / "rgb" / f"{first:06d}.png")
            frame1 = read_rgb(scene_dir / "rgb" / f"{second:06d}.png")
            mask0 = np.load(partial)["first"].astype(bool)
            mask1 = propagate_mask(predictor, frame0, frame1, mask0)
            np.savez_compressed(mask_path(masks_dir, record["scene_id"], first, second),
                                first=mask0, second=mask1)
            partial.unlink()
            record.update({"pair_ready": True, "source": "generated",
                           "endpoint_area_fraction": [float(mask0.mean()),
                                                      float(mask1.mean())]})
        except Exception as error:
            record.update({"pair_ready": False,
                           "reason": f"propagation:{type(error).__name__}:{error}"})
    records.extend(pending)
    ready = sum(bool(record.get("pair_ready")) for record in records)
    return {"schema": "tless_sam2_masks_v1", "pair_count": len(records),
            "pairs_ready": int(ready), "target_scores_produced": False,
            "records": records}


def variant_mask(mask, variant):
    mask = np.asarray(mask, bool)
    if variant == "raw":
        return mask
    if variant == "erode3":
        return binary_erosion(mask, iterations=3)
    if variant == "dilate3":
        return binary_dilation(mask, iterations=3)
    raise ValueError(variant)


def score_pair(rtb, rdb, root, record, masks, variant):
    """The frozen process_pair flow with the SAM2 mask as the only changed input."""
    scene_id = record["scene_id"]
    first, second = record["pair"]
    object_id = record["object_id"]
    scene = Path(root) / "test_primesense" / f"{scene_id:06d}"
    metadata = json.loads((scene / "scene_camera.json").read_text(encoding="utf-8"))
    camera0, camera1 = metadata[str(first)], metadata[str(second)]
    mask0 = variant_mask(masks["first"], variant)
    mask1 = variant_mask(masks["second"], variant)
    depth0 = rtb.read_png(scene / "depth" / f"{first:06d}.png")
    depth1 = rtb.read_png(scene / "depth" / f"{second:06d}.png")
    weld = rtb.camera_matrix(camera1) @ np.linalg.inv(rtb.camera_matrix(camera0))

    backgrounds = []
    for image_id, depth, mask, camera in ((first, depth0, mask0, camera0),
                                           (second, depth1, mask1, camera1)):
        loaded = rtb.backproject(depth, ~mask, camera,
                                 rdb.stable_seed("tless-background", scene_id, image_id),
                                 rtb.BACKGROUND_CAP, rtb.BACKGROUND_MIN_POINTS)
        if loaded is None:
            return {"abstained": True, "reason": "insufficient_background_support"}
        backgrounds.append(loaded)
    background_residual = rdb.dense_score(
        rdb.apply_transform(weld, backgrounds[0][0]), backgrounds[1][0])

    clouds = {}
    raw_counts = None
    for cap in rtb.TARGET_CAPS:
        pair_clouds = []
        for image_id, depth, mask, camera in ((first, depth0, mask0, camera0),
                                               (second, depth1, mask1, camera1)):
            loaded = rtb.backproject(depth, mask, camera,
                                     rdb.stable_seed("tless-target", scene_id, image_id,
                                                     object_id, cap),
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

    true_predictions = {cap: rdb.apply_transform(weld, pair_clouds[0])
                        for cap, pair_clouds in clouds.items()}
    center = true_predictions[600].mean(0)
    refit = rdb.quotient_refit_residual(*clouds[600])
    candidates = sorted(rtb.candidate_deltas(center),
                        key=lambda item: rdb.stable_hash("tless-candidate", scene_id,
                                                         first, item[0]))
    rows = []
    for name, task, delta in candidates:
        if name in record["excluded_candidates"]:
            continue
        row = {"sequence": f"{scene_id:06d}", "scene_id": scene_id,
               "pair": [first, second], "object_id": object_id,
               "candidate": name, "task": task, "variant": variant, "scores": {}}
        for cap, pair_clouds in clouds.items():
            observed = pair_clouds[1]
            true_predicted = true_predictions[cap]
            wrong_predicted = rdb.apply_transform(delta, true_predicted)
            true_scores = rdb.method_scores(true_predicted, observed)
            wrong_scores = rdb.method_scores(wrong_predicted, observed)
            for method in ("centroid", "covariance", "dense", "directed"):
                row["scores"][f"{method}_{cap}"] = {
                    "reference": true_scores[method], "opposed": wrong_scores[method]}
        key = "centroid_600" if task == "translation" else "covariance_600"
        row["scores"]["task_heuristic"] = dict(row["scores"][key])
        row["scores"]["candidate_refit"] = {"reference": refit, "opposed": refit}
        rows.append(row)
    return {"abstained": False, "background_residual": background_residual,
            "target_raw_counts": raw_counts, "rows": rows}


def stage_score(root, frozen, masks_dir, frozen_code_dir):
    sys.path.insert(0, str(frozen_code_dir))
    import run_dexycb_boundary as rdb
    import run_tless_boundary as rtb
    masks_manifest = json.loads((Path(masks_dir) / "masks_manifest.json")
                                .read_text(encoding="utf-8"))
    results = {variant: [] for variant in MASK_VARIANTS}
    pair_records = []
    for record in masks_manifest["records"]:
        entry = {key: record[key] for key in ("scene_id", "pair", "object_id")}
        if not record.get("pair_ready"):
            entry.update({"abstained": True,
                          "reason": record.get("reason", "mask_unavailable")})
            pair_records.append(entry)
            continue
        masks = np.load(mask_path(masks_dir, record["scene_id"], *record["pair"]))
        entry["variants"] = {}
        for variant in MASK_VARIANTS:
            outcome = score_pair(rtb, rdb, root, record, masks, variant)
            entry["variants"][variant] = {key: value for key, value in outcome.items()
                                          if key != "rows"}
            if not outcome["abstained"]:
                results[variant].extend(outcome["rows"])
        pair_records.append(entry)
    return {"schema": "tless_sam2_arm_v1", "target_scores_produced": True,
            "pair_records": pair_records,
            "rows_by_variant": {variant: rows for variant, rows in results.items()},
            "row_counts": {variant: len(rows) for variant, rows in results.items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("masks", "score"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--masks-dir", type=Path, required=True)
    parser.add_argument("--precheck-dir", type=Path)
    parser.add_argument("--sam-repo", type=Path)
    parser.add_argument("--sam-checkpoint", type=Path)
    parser.add_argument("--frozen-code-dir", type=Path)
    parser.add_argument("--control1-confirmed", action="store_true",
                        help="caller asserts the same-session GT replication byte-check passed")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "masks":
        payload = stage_masks(args.root, args.frozen, args.masks_dir, args.precheck_dir,
                              args.sam_repo, args.sam_checkpoint)
        (Path(args.masks_dir) / "masks_manifest.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        if not args.control1_confirmed:
            raise SystemExit("refusing to score: control-1 byte-replication not confirmed")
        payload = stage_score(args.root, args.frozen, args.masks_dir, args.frozen_code_dir)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    summary = {key: payload[key] for key in payload
               if key in ("pair_count", "pairs_ready", "row_counts")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
