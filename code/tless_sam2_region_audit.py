"""Post-score region-identity audit (protocol section 4 control 2, endpoint E4).

Opens GT `mask_visib` files ONLY now that all SAM2 scores are written (enforced by
requiring the scores file to exist and carry `target_scores_produced: true`). Reports the
overlap distribution between each SAM2 region and annotated object instances. This audit
cannot filter pairs or alter scores; it produces reporting data only.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def read_mask(path):
    data = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    return np.asarray(data) > 0


def max_iou(region, scene_dir, image_id):
    best, best_name = 0.0, None
    region = np.asarray(region, bool)
    for path in sorted((scene_dir / "mask_visib").glob(f"{image_id:06d}_*.png")):
        mask = read_mask(path)
        union = float(np.logical_or(region, mask).sum())
        if union == 0:
            continue
        iou = float(np.logical_and(region, mask).sum()) / union
        if iou > best:
            best, best_name = iou, path.name
    return best, best_name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--masks-dir", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    scores = json.loads(args.scores.read_text(encoding="utf-8"))
    if scores.get("target_scores_produced") is not True:
        raise SystemExit("refusing to audit: scores not yet produced")
    manifest = json.loads((args.masks_dir / "masks_manifest.json").read_text(encoding="utf-8"))

    records = []
    for record in manifest["records"]:
        if not record.get("pair_ready"):
            continue
        scene_id = record["scene_id"]
        first, second = record["pair"]
        scene_dir = args.root / "test_primesense" / f"{scene_id:06d}"
        masks = np.load(args.masks_dir / f"s{scene_id:02d}_{first}_{second}.npz")
        iou0, name0 = max_iou(masks["first"], scene_dir, first)
        iou1, name1 = max_iou(masks["second"], scene_dir, second)
        records.append({"scene_id": scene_id, "pair": [first, second],
                        "frozen_object_id": record["object_id"],
                        "iou_frame0": iou0, "best_instance_frame0": name0,
                        "iou_frame1": iou1, "best_instance_frame1": name1})

    ious = np.array([record["iou_frame0"] for record in records])
    payload = {"schema": "tless_sam2_region_audit_v1", "pair_count": len(records),
               "summary": {"median_iou_frame0": float(np.median(ious)),
                           "fraction_iou_ge_50": float((ious >= 0.5).mean()),
                           "fraction_iou_ge_25": float((ious >= 0.25).mean()),
                           "fraction_iou_lt_05": float((ious < 0.05).mean())},
               "records": records}
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
