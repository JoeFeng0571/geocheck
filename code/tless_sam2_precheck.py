"""Pre-check gate (protocol section 3.0) for the T-LESS SAM2 sensitivity analysis.

Runs ONLY SAM2 generation + propagation on the frozen pairs of the three pre-fixed scenes
{1, 10, 20} and evaluates the outcome-blind go/no-go criterion fixed in
`SENSITIVITY_PROTOCOL_TLESS_SAM2_20260720.md` section 3.0 as corrected by Amendment 1:

    proceed iff  median max-IoU >= 0.25 across the 12 pairs
            AND  >= 8/12 pairs survive propagation (frame-1 region >= 2,000 px).

No target score exists or is produced at this stage. GT `mask_visib` files are
already-consumed inputs of the frozen run and are read here only to compute the
region-identity IoU that the gate is defined on. A pair whose generation stage yields no
qualifying proposal counts as IoU 0.0 and non-surviving (conservative; full distribution
reported either way, endpoint E0).

SAM2 identity checks, the proposal selection rule, and the propagation routine are copied
verbatim from the ITODD-frozen machinery (`run_itodd_deprivileged.py`,
`itodd_deprivileged_core.py`); their SHA-256 values are recorded in the execution manifest.
"""

import argparse
import gc
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

# Frozen SAM2 identity (verbatim from run_itodd_deprivileged.py).
EXPECTED_SAM2_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
EXPECTED_SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
EXPECTED_SAM2_CHECKPOINT_BYTES = 898083611
EXPECTED_SAM2_CHECKPOINT_SHA256 = \
    "2647878D5DFA5098F2F8649825738A9345572BAE2D4350A2468587ECE47DD318"

# Frozen proposal filters (verbatim from itodd_deprivileged_core.py).
AREA_RANGE = (0.02, 0.30)

# Pre-fixed pre-check population: the frozen qualified pairs of scenes 1, 10, 20, read from
# the frozen artifact `results_20260720_tless_external.json` (never modified here).
PRECHECK_PAIRS = {
    1: [(109, 127), (220, 230), (314, 323), (402, 418)],
    10: [(71, 80), (196, 208), (301, 310), (395, 415)],
    20: [(81, 88), (197, 208), (288, 298), (378, 398)],
}

# Gate thresholds, fixed in protocol v1.1 section 3.0 before any result existed.
IOU_MEDIAN_FLOOR = 0.25
SURVIVAL_FLOOR = 8
SURVIVAL_MIN_PIXELS = 2000


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def verify_sam2(repo, checkpoint):
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    if commit != EXPECTED_SAM2_COMMIT:
        raise RuntimeError(f"SAM2 commit {commit} != frozen {EXPECTED_SAM2_COMMIT}")
    status = subprocess.run(["git", "-C", str(repo), "status", "--porcelain",
                             "--untracked-files=no"],
                            capture_output=True, text=True, check=True).stdout.strip()
    if status:
        raise RuntimeError("SAM2 tracked source tree is modified")
    if not (Path(repo) / EXPECTED_SAM2_CONFIG).is_file():
        raise RuntimeError("frozen SAM2 configuration is missing")
    checkpoint = Path(checkpoint)
    if checkpoint.stat().st_size != EXPECTED_SAM2_CHECKPOINT_BYTES:
        raise RuntimeError("SAM2 checkpoint size mismatch")
    if sha256(checkpoint) != EXPECTED_SAM2_CHECKPOINT_SHA256:
        raise RuntimeError("SAM2 checkpoint hash mismatch")


def select_automatic_proposal(proposals, image_shape):
    """Verbatim copy of itodd_deprivileged_core.select_automatic_proposal."""
    height, width = image_shape[:2]
    area = float(height * width)
    center = np.array([0.5 * width, 0.5 * height])
    qualified = []
    for index, proposal in enumerate(proposals):
        mask = np.asarray(proposal["segmentation"], dtype=bool)
        if mask.shape != (height, width):
            continue
        fraction = float(mask.sum() / area)
        yy, xx = np.where(mask)
        if not (AREA_RANGE[0] <= fraction <= AREA_RANGE[1]) or len(xx) == 0:
            continue
        if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
            continue
        distance = float(np.linalg.norm(np.array([xx.mean(), yy.mean()]) - center))
        key = (-float(proposal.get("predicted_iou", 0.0)),
               -float(proposal.get("stability_score", 0.0)), distance, index)
        qualified.append((key, index, mask))
    if not qualified:
        raise ValueError("no automatic proposal passes the frozen support rules")
    key, index, mask = min(qualified, key=lambda item: item[0])
    return mask, {"proposal_index": int(index), "area_fraction": float(mask.mean()),
                  "selection_key": [float(item) for item in key[:-1]] + [int(key[-1])]}


def load_sam2_image(checkpoint, repo):
    sys.path.insert(0, str(repo))
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2
    model = build_sam2(EXPECTED_SAM2_CONFIG, str(checkpoint), device="cuda",
                      apply_postprocessing=False)
    return SAM2AutomaticMaskGenerator(model, points_per_side=32,
                                      pred_iou_thresh=0.80, stability_score_thresh=0.90)


def load_sam2_video(checkpoint, repo):
    sys.path.insert(0, str(repo))
    from sam2.build_sam import build_sam2_video_predictor
    return build_sam2_video_predictor(EXPECTED_SAM2_CONFIG, str(checkpoint), device="cuda")


def propagate_mask(predictor, first, second, first_mask):
    """Verbatim copy of run_itodd_deprivileged.propagate_mask."""
    with tempfile.TemporaryDirectory(prefix="tless_sam2_") as directory:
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
                result = (logits[object_ids.index(1)] > 0).detach().cpu().numpy() \
                    .squeeze().astype(bool)
                break
        if result is None:
            raise ValueError("SAM2 did not return the second frame")
        return result


def read_rgb(path):
    data = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if data is None:
        raise ValueError(f"unreadable image: {path}")
    return cv2.cvtColor(data, cv2.COLOR_BGR2RGB)


def instance_masks(scene_dir, image_id):
    """All annotated instance masks of one frame at native resolution."""
    for path in sorted((scene_dir / "mask_visib").glob(f"{image_id:06d}_*.png")):
        mask = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        yield path.name, np.asarray(mask) > 0


def max_iou(region, scene_dir, image_id):
    best, best_name = 0.0, None
    region = np.asarray(region, bool)
    for name, mask in instance_masks(scene_dir, image_id):
        if mask.shape != region.shape:
            raise ValueError(f"mask shape mismatch: {name}")
        union = float(np.logical_or(region, mask).sum())
        if union == 0:
            continue
        iou = float(np.logical_and(region, mask).sum()) / union
        if iou > best:
            best, best_name = iou, name
    return best, best_name


def run(root, sam_repo, sam_checkpoint, output_dir):
    verify_sam2(sam_repo, sam_checkpoint)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []

    generator = load_sam2_image(sam_checkpoint, sam_repo)
    for scene_id, pairs in PRECHECK_PAIRS.items():
        scene_dir = Path(root) / "test_primesense" / f"{scene_id:06d}"
        for first, second in pairs:
            record = {"scene_id": scene_id, "pair": [first, second]}
            try:
                image = read_rgb(scene_dir / "rgb" / f"{first:06d}.png")
                proposals = generator.generate(image)
                mask0, selection = select_automatic_proposal(proposals, image.shape)
                record.update({"generation_ready": True, "selection": selection,
                               "proposal_count": len(proposals)})
                np.savez_compressed(output_dir / f"s{scene_id:02d}_{first}_{second}_first.npz",
                                    first=mask0)
            except Exception as error:  # conservative: counts as IoU 0, non-surviving
                record.update({"generation_ready": False,
                               "reason": f"proposal:{type(error).__name__}:{error}"})
            records.append(record)
    del generator
    gc.collect()
    import torch
    torch.cuda.empty_cache()

    predictor = load_sam2_video(sam_checkpoint, sam_repo)
    for record in records:
        scene_id = record["scene_id"]
        first, second = record["pair"]
        scene_dir = Path(root) / "test_primesense" / f"{scene_id:06d}"
        if not record.get("generation_ready"):
            record.update({"survives": False, "max_iou": 0.0})
            continue
        mask0 = np.load(output_dir / f"s{scene_id:02d}_{first}_{second}_first.npz")["first"]
        iou0, name0 = max_iou(mask0, scene_dir, first)
        record.update({"max_iou": iou0, "best_instance": name0})
        try:
            frame0 = read_rgb(scene_dir / "rgb" / f"{first:06d}.png")
            frame1 = read_rgb(scene_dir / "rgb" / f"{second:06d}.png")
            mask1 = propagate_mask(predictor, frame0, frame1, mask0.astype(bool))
            pixels = int(mask1.sum())
            iou1, name1 = max_iou(mask1, scene_dir, second)
            record.update({"propagated_pixels": pixels,
                           "survives": bool(pixels >= SURVIVAL_MIN_PIXELS),
                           "max_iou_frame1": iou1, "best_instance_frame1": name1})
            np.savez_compressed(output_dir / f"s{scene_id:02d}_{first}_{second}.npz",
                                first=mask0, second=mask1)
        except Exception as error:
            record.update({"survives": False,
                           "reason": f"propagation:{type(error).__name__}:{error}"})

    ious = [record["max_iou"] for record in records]
    survivors = sum(bool(record.get("survives")) for record in records)
    gate = {"pair_count": len(records),
            "median_max_iou": float(np.median(ious)),
            "iou_all": ious,
            "survivors": int(survivors),
            "gate_iou_pass": bool(np.median(ious) >= IOU_MEDIAN_FLOOR),
            "gate_survival_pass": bool(survivors >= SURVIVAL_FLOOR)}
    gate["proceed"] = bool(gate["gate_iou_pass"] and gate["gate_survival_pass"])
    payload = {"schema": "tless_sam2_precheck_v1",
               "sam2_commit": EXPECTED_SAM2_COMMIT,
               "sam2_checkpoint_sha256": EXPECTED_SAM2_CHECKPOINT_SHA256,
               "target_scores_produced": False,
               "gate": gate, "records": records}
    (output_dir / "precheck.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--sam-repo", type=Path, required=True)
    parser.add_argument("--sam-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    payload = run(args.root, args.sam_repo, args.sam_checkpoint, args.output_dir)
    print(json.dumps(payload["gate"], indent=2))


if __name__ == "__main__":
    main()
