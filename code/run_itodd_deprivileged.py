"""Frozen four-stage runner for the ITODD deprivileged confirmation.

Remote dependencies: the official VGGT/Pi3 repositories and the official SAM2
repository/checkpoint. BOP annotations are neither imported nor opened.
"""

import argparse
import gc
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.stats import binomtest

from itodd_deprivileged_core import (
    MASK_VARIANTS,
    apply_similarity,
    fit_predicted_weld,
    mask_variants,
    object_cloud,
    quantile_adjacent_pairs,
    resize_mask,
    score_pair,
    stable_seed,
    tie_correct,
)
from rrc2020_reconstruction_quality import load_backbone


PROTOCOL = Path(__file__).resolve().parents[1] / "PREREG_ITODD_DEPRIVILEGED_CONFIRMATION_20260721.md"
ANALYSIS_AMENDMENT = Path(__file__).resolve().parents[1] / "AMENDMENT_ITODD_ANALYSIS_TOTALITY_20260720.md"
DATA_RUNNER_SHA256 = "2A173E9CC7A19491D1AF113F3A552628A59310F5C4C3DF0426853FC34D18A72B"
IMAGE_FOLDERS = ("gray",)
EXPECTED_SAM2_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
EXPECTED_SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
EXPECTED_SAM2_CHECKPOINT_BYTES = 898083611
EXPECTED_SAM2_CHECKPOINT_SHA256 = "2647878D5DFA5098F2F8649825738A9345572BAE2D4350A2468587ECE47DD318"
FORBIDDEN_QUALITY_KEYS = ("score", "candidate", "accuracy", "label", "success", "ground_truth",
                          "gt_", "pose", "depth", "iou")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def frozen_hashes():
    return {"protocol_sha256": sha256(PROTOCOL), "runner_sha256": sha256(__file__),
            "sam2_commit": EXPECTED_SAM2_COMMIT,
            "sam2_checkpoint_sha256": EXPECTED_SAM2_CHECKPOINT_SHA256}


def frozen_data_hashes():
    hashes = frozen_hashes()
    hashes["runner_sha256"] = DATA_RUNNER_SHA256
    return hashes


def verify_sam2(repo, checkpoint):
    repo, checkpoint = Path(repo), Path(checkpoint)
    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if commit != EXPECTED_SAM2_COMMIT:
        raise RuntimeError(f"SAM2 commit {commit} != frozen {EXPECTED_SAM2_COMMIT}")
    modified = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
        text=True).strip()
    if modified:
        raise RuntimeError("SAM2 tracked source tree is modified")
    if not (repo / EXPECTED_SAM2_CONFIG).is_file():
        raise RuntimeError("frozen SAM2 configuration is missing")
    if checkpoint.stat().st_size != EXPECTED_SAM2_CHECKPOINT_BYTES:
        raise RuntimeError("SAM2 checkpoint size mismatch")
    if sha256(checkpoint) != EXPECTED_SAM2_CHECKPOINT_SHA256:
        raise RuntimeError("SAM2 checkpoint hash mismatch")


def assert_quality_schema(payload):
    def walk(value):
        if isinstance(value, dict):
            for key, child in value.items():
                lowered = key.lower()
                if any(token in lowered for token in FORBIDDEN_QUALITY_KEYS):
                    raise RuntimeError(f"forbidden quality key: {key}")
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)
    walk(payload)


def read_rgb(path, size=None):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"cannot decode {path}")
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=-1)
    else:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.dtype != np.uint8:
        low, high = np.percentile(image, [0.5, 99.5])
        image = np.clip((image.astype(float) - low) * 255.0 / max(high - low, 1.0), 0, 255).astype(np.uint8)
    if size is not None:
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    return image


def discover(root):
    root = Path(root)
    scenes = []
    for folder_name in IMAGE_FOLDERS:
        for folder in sorted(root.rglob(folder_name)):
            if not folder.is_dir():
                continue
            files = sorted([item for item in folder.iterdir()
                            if item.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff")])
            by_id = {int(item.stem): item for item in files if item.stem.isdigit()}
            scene_id = folder.parent.name
            pairs = quantile_adjacent_pairs(by_id)
            scenes.append({"scene_id": scene_id, "folder": str(folder),
                           "pairs": [{"pair_id": f"{scene_id}_{a:06d}_{b:06d}",
                                      "first_id": a, "second_id": b,
                                      "first": str(by_id[a]), "second": str(by_id[b])}
                                     for a, b in pairs]})
    if not scenes:
        raise ValueError("no gray scene folders found")
    return scenes


def load_sam2_image(config, checkpoint, repo):
    sys.path.insert(0, str(repo))
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2
    model = build_sam2(config, str(checkpoint), device="cuda", apply_postprocessing=False)
    return SAM2AutomaticMaskGenerator(model, points_per_side=32,
                                      pred_iou_thresh=0.80, stability_score_thresh=0.90)


def load_sam2_video(config, checkpoint, repo):
    sys.path.insert(0, str(repo))
    from sam2.build_sam import build_sam2_video_predictor
    return build_sam2_video_predictor(config, str(checkpoint), device="cuda")


def propagate_mask(predictor, first, second, first_mask):
    with tempfile.TemporaryDirectory(prefix="itodd_sam2_") as directory:
        directory = Path(directory)
        cv2.imwrite(str(directory / "00000.jpg"), cv2.cvtColor(first, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(directory / "00001.jpg"), cv2.cvtColor(second, cv2.COLOR_RGB2BGR))
        state = predictor.init_state(video_path=str(directory))
        predictor.reset_state(state)
        predictor.add_new_mask(inference_state=state, frame_idx=0, obj_id=1, mask=first_mask)
        result = None
        for frame_index, object_ids, logits in predictor.propagate_in_video(state):
            if int(frame_index) == 1:
                object_ids = [int(item) for item in np.asarray(object_ids).reshape(-1)]
                result = (logits[object_ids.index(1)] > 0).detach().cpu().numpy().squeeze().astype(bool)
                break
        if result is None:
            raise ValueError("SAM2 did not return the second frame")
        return result


def run_masks(root, output_dir, sam_repo, sam_checkpoint):
    verify_sam2(sam_repo, sam_checkpoint)
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    scenes = discover(root)
    generator = load_sam2_image(EXPECTED_SAM2_CONFIG, sam_checkpoint, sam_repo)
    records = []
    for scene in scenes:
        for pair in scene["pairs"]:
            record = {key: pair[key] for key in ("pair_id", "first_id", "second_id")}
            record["scene_id"] = scene["scene_id"]
            try:
                first = read_rgb(pair["first"])
                proposals = generator.generate(first)
                from itodd_deprivileged_core import select_automatic_proposal
                selected, selection = select_automatic_proposal(proposals, first.shape)
                np.savez_compressed(output_dir / f"{pair['pair_id']}_first.npz", first=selected)
                record.update({"first_path": pair["first"], "second_path": pair["second"],
                               "selection": selection, "first_ready": True})
            except Exception as error:
                record.update({"first_ready": False,
                               "reason": f"proposal:{type(error).__name__}:{error}"})
            records.append(record)
    del generator; gc.collect(); torch.cuda.empty_cache()

    predictor = load_sam2_video(EXPECTED_SAM2_CONFIG, sam_checkpoint, sam_repo)
    for record in records:
        if not record["first_ready"]:
            record["pair_ready"] = False
            continue
        try:
            first, second = read_rgb(record["first_path"]), read_rgb(record["second_path"])
            selected = np.load(output_dir / f"{record['pair_id']}_first.npz")["first"].astype(bool)
            propagated = propagate_mask(predictor, first, second, selected)
            np.savez_compressed(output_dir / f"{record['pair_id']}.npz",
                                first=selected, second=propagated)
            (output_dir / f"{record['pair_id']}_first.npz").unlink()
            record["pair_ready"] = True
            record["endpoint_area_fraction"] = [float(selected.mean()), float(propagated.mean())]
        except Exception as error:
            record.update({"pair_ready": False,
                           "reason": f"propagation:{type(error).__name__}:{error}"})
    payload = {"schema": "itodd_predicted_regions_v1", **frozen_hashes(),
               "annotation_fields_read": False, "scenes": scenes, "records": records}
    (output_dir / "manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def reconstruct_pair(record, mask_dir, backbone, loaded, cache_dir):
    from itodd_deprivileged_core import MODEL_SIZE
    images = np.stack([read_rgb(record["first_path"], MODEL_SIZE),
                       read_rgb(record["second_path"], MODEL_SIZE)])
    masks_raw = np.load(Path(mask_dir) / f"{record['pair_id']}.npz")
    masks = np.stack([resize_mask(masks_raw["first"]), resize_mask(masks_raw["second"])])
    region_pixels = masks.reshape(2, -1).sum(axis=1).astype(int).tolist()
    model, reconstruct = loaded
    points, confidence, _ = reconstruct(images, model)
    weld, transform = fit_predicted_weld(images, points, confidence, masks,
                                          stable_seed(record["pair_id"]))
    support = []
    for endpoint in range(2):
        _, count = object_cloud(points[endpoint], confidence[endpoint], masks[endpoint],
                                cap=600, seed=stable_seed(f"{record['pair_id']}:{endpoint}"))
        support.append(int(count))
    passed = bool(min(region_pixels) >= 400 and weld.get("pass", False)
                  and min(support) >= 300)
    cache_path = Path(cache_dir) / f"{record['pair_id']}.npz"
    if transform is not None:
        np.savez_compressed(cache_path, points=points.astype(np.float32),
                            confidence=confidence.astype(np.float32), regions=masks,
                            weld_scale=float(transform[0]), weld_rotation=transform[1],
                            weld_translation=transform[2])
    return {"scene_id": record["scene_id"], "pair_id": record["pair_id"],
            "region_pixel_count": region_pixels, "target_support": support,
            "weld": weld, "quality_pass": passed,
            "cache_written": bool(transform is not None)}


def run_reconstruct(mask_dir, output_dir, backbone):
    mask_dir, output_dir = Path(mask_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "cache"; cache_dir.mkdir(exist_ok=True)
    manifest = json.loads((mask_dir / "manifest.json").read_text(encoding="utf-8"))
    if {key: manifest[key] for key in frozen_hashes()} != frozen_hashes():
        raise RuntimeError("frozen hash mismatch in target-region manifest")
    loaded = load_backbone(backbone)
    records = []
    for record in manifest["records"]:
        if not record.get("pair_ready", False):
            result = {"scene_id": record["scene_id"], "pair_id": record["pair_id"],
                      "quality_pass": False, "reason": "region_stage_failed"}
        else:
            try:
                result = reconstruct_pair(record, mask_dir, backbone, loaded, cache_dir)
            except Exception as error:
                result = {"scene_id": record["scene_id"], "pair_id": record["pair_id"],
                          "quality_pass": False,
                          "reason": f"reconstruction:{type(error).__name__}:{error}"}
        records.append(result)
        gc.collect(); torch.cuda.empty_cache()
    payload = {"schema": "itodd_reconstruction_quality_v1", "backbone": backbone,
               **frozen_hashes(), "annotation_fields_read": False,
               "scene_count": len(manifest["scenes"]),
               "pair_count": len(records), "qualified_pair_count": sum(item["quality_pass"] for item in records),
               "records": records}
    assert_quality_schema(payload)
    (output_dir / "quality.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def run_score(quality_path, output_path):
    quality_path, output_path = Path(quality_path), Path(output_path)
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    assert_quality_schema(quality)
    expected = frozen_hashes()
    if any(quality.get(key) != value for key, value in expected.items()):
        raise RuntimeError("frozen hash mismatch in quality artifact")
    if quality.get("schema") != "itodd_reconstruction_quality_v1":
        raise RuntimeError("unexpected quality artifact schema")
    if quality.get("backbone") not in ("vggt", "pi3"):
        raise RuntimeError("unexpected reconstruction backbone")
    rows, coverage = [], {variant: 0 for variant in MASK_VARIANTS}
    cache_dir = quality_path.parent / "cache"
    for record in quality["records"]:
        if not record["quality_pass"]:
            continue
        cache = np.load(cache_dir / f"{record['pair_id']}.npz")
        points, confidence, raw = cache["points"], cache["confidence"], cache["regions"]
        transform = (float(cache["weld_scale"]), cache["weld_rotation"], cache["weld_translation"])
        endpoint_variants = [mask_variants(raw[index]) for index in range(2)]
        for variant in MASK_VARIANTS:
            source, count0 = object_cloud(points[0], confidence[0], endpoint_variants[0][variant],
                                          600, stable_seed(f"{record['pair_id']}:{variant}:0"))
            target, count1 = object_cloud(points[1], confidence[1], endpoint_variants[1][variant],
                                          600, stable_seed(f"{record['pair_id']}:{variant}:1"))
            if min(count0, count1) < 300:
                continue
            coverage[variant] += 1
            source = apply_similarity(transform, source)
            rows.append({"scene_id": record["scene_id"], "pair_id": record["pair_id"],
                         "variant": variant, "support": [count0, count1],
                         "comparisons": score_pair(source, target)})
    payload = {"schema": "itodd_deprivileged_scores_v1", "backbone": quality["backbone"],
               **expected, "annotation_fields_read": False,
               "scene_count": quality["scene_count"], "pair_count": quality["pair_count"],
               "quality_pair_count": quality["qualified_pair_count"],
               "quality_records": quality["records"], "coverage": coverage, "rows": rows}
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def scene_values(payload, variant, method):
    grouped = {}
    for row in payload["rows"]:
        if row["variant"] != variant:
            continue
        values = [tie_correct(item["correct"][method], item["wrong"][method])
                  for item in row["comparisons"]]
        grouped.setdefault(row["scene_id"], []).extend(values)
    return {key: float(np.mean(value)) for key, value in grouped.items()}


def summarize(values, seed=20260721):
    array = np.asarray(list(values.values()), float)
    if len(array) == 0:
        return {"n_scenes": 0, "estimate": None, "ci90": [None, None],
                "ci95": [None, None], "leave_one_scene_out": []}
    rng = np.random.RandomState(seed)
    boot = array[rng.randint(0, len(array), size=(10000, len(array)))].mean(1)
    leave_one_out = ([float(np.delete(array, index).mean()) for index in range(len(array))]
                     if len(array) > 1 else [])
    return {"n_scenes": len(array), "estimate": float(array.mean()),
            "ci90": np.percentile(boot, [5.0, 95.0]).astype(float).tolist(),
            "ci95": np.percentile(boot, [2.5, 97.5]).astype(float).tolist(),
            "leave_one_scene_out": leave_one_out}


def summarize_difference(first, second, seed=20260721):
    keys = sorted(set(first) & set(second))
    differences = np.asarray([first[key] - second[key] for key in keys], float)
    summary = summarize(dict(zip(keys, differences)), seed)
    nonzero = differences[np.abs(differences) > 1e-12]
    summary["positive_fraction_nonzero"] = (float(np.mean(nonzero > 0)) if len(nonzero) else None)
    summary["nonzero_scenes"] = int(len(nonzero))
    summary["sign_test_p_one_sided"] = (float(binomtest(int(np.sum(nonzero > 0)), len(nonzero),
                                                       0.5, alternative="greater").pvalue)
                                         if len(nonzero) else 1.0)
    return summary


def analyze(score_path, output_path, pi3_path=None):
    payload = json.loads(Path(score_path).read_text(encoding="utf-8"))
    expected = frozen_data_hashes()
    if any(payload.get(key) != value for key, value in expected.items()):
        raise RuntimeError("frozen hash mismatch in score artifact")
    if payload.get("schema") != "itodd_deprivileged_scores_v1":
        raise RuntimeError("unexpected score artifact schema")
    if payload.get("backbone") != "vggt":
        raise RuntimeError("confirmatory primary must use VGGT")
    metrics = {}
    for variant in MASK_VARIANTS:
        values = {method: scene_values(payload, variant, method)
                  for method in ("candidate_refit", "centroid", "moment234", "dense")}
        metrics[variant] = {method: summarize(item) for method, item in values.items()}
        metrics[variant]["dense_minus_centroid"] = summarize_difference(values["dense"], values["centroid"])
        metrics[variant]["dense_minus_moment234"] = summarize_difference(values["dense"], values["moment234"])
    raw = metrics["raw"]
    qualified_scenes = raw["dense"]["n_scenes"]
    premise = payload["scene_count"] >= 10 and qualified_scenes >= 8
    mechanism = bool(premise and raw["candidate_refit"]["estimate"] is not None
                     and raw["candidate_refit"]["ci90"][0] >= 0.45
                     and raw["candidate_refit"]["ci90"][1] <= 0.55
                     and raw["centroid"]["ci90"][0] >= 0.45
                     and raw["centroid"]["ci90"][1] <= 0.55
                     and raw["dense"]["estimate"] >= 0.70 and raw["dense"]["ci95"][0] > 0.60
                     and raw["dense_minus_centroid"]["ci95"][0] > 0)
    strong = bool(mechanism and raw["dense_minus_moment234"]["ci95"][0] > 0
                  and (raw["dense_minus_moment234"]["positive_fraction_nonzero"] or 0) >= 0.70)
    raw_coverage = payload["coverage"]["raw"]
    robust = bool(premise and all(
        payload["coverage"][variant] >= 0.70 * raw_coverage
        and metrics[variant]["dense"]["estimate"] is not None
        and metrics[variant]["dense"]["estimate"] >= 0.60
        and metrics[variant]["dense_minus_moment234"]["estimate"] is not None
        and metrics[variant]["dense_minus_moment234"]["estimate"] >= 0
        for variant in MASK_VARIANTS[1:]))
    confirmatory_status = ("premise_not_met" if not premise else
                           "pass" if mechanism and strong and robust else "fail")
    result = {"schema": "itodd_deprivileged_analysis_v1", "backbone": payload["backbone"],
              **expected, "analysis_runner_sha256": sha256(__file__),
              "analysis_amendment_sha256": sha256(ANALYSIS_AMENDMENT),
              "metrics": metrics, "coverage": payload["coverage"],
              "attempts": {"scene_count": payload["scene_count"],
                           "pair_count": payload.get("pair_count"),
                           "quality_pair_count": payload["quality_pair_count"]},
              "quality_records": payload.get("quality_records", []),
              "confirmatory_status": confirmatory_status,
              "gates": {"premise": premise, "mechanism": mechanism,
                        "strong_baseline": strong, "mask_robustness": bool(robust)}}
    if pi3_path is not None:
        pi3 = json.loads(Path(pi3_path).read_text(encoding="utf-8"))
        if any(pi3.get(key) != value for key, value in expected.items()):
            raise RuntimeError("frozen hash mismatch in Pi3 score artifact")
        if pi3.get("schema") != "itodd_deprivileged_scores_v1" or pi3.get("backbone") != "pi3":
            raise RuntimeError("replication input must be a Pi3 score artifact")
        pi3_dense = scene_values(pi3, "raw", "dense")
        pi3_moment = scene_values(pi3, "raw", "moment234")
        pi3_delta = summarize_difference(pi3_dense, pi3_moment)
        primary = raw["dense_minus_moment234"]["estimate"]
        result["pi3_replication"] = {"delta": pi3_delta,
                                     "pass": bool(pi3_delta["estimate"] is not None
                                                  and pi3_delta["estimate"] > 0
                                                  and pi3_delta["ci95"][0] <= primary <= pi3_delta["ci95"][1])}
    Path(output_path).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="stage", required=True)
    masks = sub.add_parser("masks")
    masks.add_argument("--root", type=Path, required=True); masks.add_argument("--output-dir", type=Path, required=True)
    masks.add_argument("--sam-repo", type=Path, required=True)
    masks.add_argument("--sam-checkpoint", type=Path, required=True)
    reconstruct = sub.add_parser("reconstruct")
    reconstruct.add_argument("--mask-dir", type=Path, required=True); reconstruct.add_argument("--output-dir", type=Path, required=True)
    reconstruct.add_argument("--backbone", choices=("vggt", "pi3"), required=True)
    score = sub.add_parser("score")
    score.add_argument("--quality", type=Path, required=True); score.add_argument("--output", type=Path, required=True)
    analysis = sub.add_parser("analyze")
    analysis.add_argument("--scores", type=Path, required=True); analysis.add_argument("--output", type=Path, required=True)
    analysis.add_argument("--pi3-scores", type=Path)
    args = parser.parse_args()
    if args.stage == "masks":
        result = run_masks(args.root, args.output_dir, args.sam_repo, args.sam_checkpoint)
    elif args.stage == "reconstruct":
        result = run_reconstruct(args.mask_dir, args.output_dir, args.backbone)
    elif args.stage == "score":
        result = run_score(args.quality, args.output)
    else:
        result = analyze(args.scores, args.output, args.pi3_scores)
    print(json.dumps({key: result[key] for key in result if key not in ("rows", "records", "scenes", "metrics")}, indent=2))


if __name__ == "__main__":
    main()
