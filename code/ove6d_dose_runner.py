"""One arm of the preregistered OVE6D dose-response experiment.

Adaptation of the official `evaluation/LMO_RCNN_OVE6D_pipeline.py`: the segmentation,
hypothesis generation, refinement, and selection flow is the official code path
(`utils.OVE6D_rcnn_full_pose`, instrumented for observation only). This wrapper adds:
  - per-arm ICP-strength knobs (existing config parameters only);
  - the preregistered translation-only repair flag (pplane_ICP.TRANSLATION_ONLY);
  - MaskRCNN detections computed once and cached, identical across arms;
  - per-detection JSON records (hypothesis error vectors, selections, poses, GT pose)
    instead of the official CSV tail.

Usage:
  ove6d_dose_runner.py --arm icpk_official --use-icp 1 --iters 20 --corr 1000 \
      --limit all --output arms/icpk_official.json [--translation-only]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from os.path import join as pjoin

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["EGL_DEVICE_ID"] = "0"

BASE = "/root/autodl-tmp/ove6d_derisk/ove6d"
os.chdir(BASE)
sys.path.append(BASE)

import cv2
import numpy as np
import torch
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--arm", required=True)
parser.add_argument("--use-icp", type=int, required=True)
parser.add_argument("--iters", type=int, default=20)
parser.add_argument("--corr", type=int, default=1000)
parser.add_argument("--translation-only", action="store_true")
parser.add_argument("--limit", default="all", help="all | smoke10 | stride2")
parser.add_argument("--detection", default="gt_mask", choices=("gt_mask", "maskrcnn"),
                    help="front end; see PREREG_OVE6D_AMENDMENT_1_20260720.md")
parser.add_argument("--masks-cache", default="/root/autodl-tmp/ove6d_derisk/rcnn_cache")
parser.add_argument("--output", required=True)
args = parser.parse_args()

from evaluation import config as cfg  # noqa: E402

cfg.USE_ICP = bool(args.use_icp)
cfg.ICP_max_iterations = args.iters
cfg.ICP_correspondences = args.corr

from evaluation import pplane_ICP  # noqa: E402

pplane_ICP.TRANSLATION_ONLY = bool(args.translation_only)

from lib import network, rendering  # noqa: E402
from dataset import LineMOD_Dataset  # noqa: E402
from evaluation import utils  # noqa: E402

DEVICE = torch.device("cuda")
datapath = Path(cfg.DATA_PATH)
eval_dataset = LineMOD_Dataset.Dataset(datapath / "lm")

rcnnIdx_to_lmoIds_dict = {0: 1, 1: 5, 2: 6, 3: 8, 4: 9, 5: 10, 6: 11, 7: 12}

cfg.DATASET_NAME = "lm"
cfg.RENDER_WIDTH = eval_dataset.cam_width
cfg.RENDER_HEIGHT = eval_dataset.cam_height
cfg.HEMI_ONLY = True

model_net = network.OVE6D().to(DEVICE)
model_net.load_state_dict(torch.load(pjoin(BASE, "checkpoints", "OVE6D_pose_model.pth")),
                          strict=True)
model_net.eval()

codebook_saving_dir = pjoin(BASE, "evaluation/object_codebooks", cfg.DATASET_NAME,
                            "zoom_{}".format(cfg.ZOOM_DIST_FACTOR),
                            "views_{}".format(str(cfg.RENDER_NUM_VIEWS)))
object_codebooks = utils.OVE6D_codebook_generation(codebook_dir=codebook_saving_dir,
                                                   model_func=model_net,
                                                   dataset=eval_dataset,
                                                   config=cfg, device=DEVICE)

# ---- MaskRCNN: compute once, cache to disk, reuse byte-identically across arms ----
cache_dir = Path(args.masks_cache)
cache_dir.mkdir(parents=True, exist_ok=True)
predictor = None


def get_gt_detections(scene_dir, view_id, pose_anno):
    """GT-mask front end (Amendment 1): one instance per annotated object, score 1.0.

    Returns the same (class-index, mask, score) triple shape the MaskRCNN path returns,
    so everything downstream is byte-identical code.
    """
    ids, masks, scores = [], [], []
    lmo_to_idx = {v: k for k, v in rcnnIdx_to_lmoIds_dict.items()}
    for ix, gt_obj in enumerate(pose_anno[str(view_id)]):
        obj_id = int(gt_obj["obj_id"])
        if obj_id not in lmo_to_idx:
            continue
        mask_file = pjoin(scene_dir, "mask_visib", f"{view_id:06d}_{ix:06d}.png")
        mask = cv2.imread(mask_file, 0)
        if mask is None or (mask > 0).sum() < 100:
            continue
        ids.append(lmo_to_idx[obj_id])
        masks.append(mask > 0)
        scores.append(1.0)
    if not ids:
        return torch.zeros(0, dtype=torch.long), torch.zeros(0, 480, 640, dtype=torch.bool), torch.zeros(0)
    return (torch.tensor(ids), torch.tensor(np.stack(masks)),
            torch.tensor(scores, dtype=torch.float32))


def get_detections(scene_id, view_id, rgb_file):
    path = cache_dir / f"{scene_id}_{view_id:06d}.npz"
    if path.is_file():
        blob = np.load(path)
        return (torch.tensor(blob["ids"]), torch.tensor(blob["masks"]),
                torch.tensor(blob["scores"]))
    global predictor
    if predictor is None:
        from detectron2 import model_zoo
        from detectron2.config import get_cfg
        from detectron2.engine import DefaultPredictor
        rcnn_cfg = get_cfg()
        rcnn_cfg.merge_from_file(model_zoo.get_config_file(
            "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
        rcnn_cfg.MODEL.WEIGHTS = pjoin(BASE, "checkpoints", "lmo_maskrcnn_model.pth")
        rcnn_cfg.MODEL.ROI_HEADS.NUM_CLASSES = 8
        rcnn_cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.001
        predictor = DefaultPredictor(rcnn_cfg)
    output = predictor(cv2.imread(str(rgb_file)))
    ids = output["instances"].pred_classes.cpu().numpy()
    masks = output["instances"].pred_masks.cpu().numpy()
    scores = output["instances"].scores.cpu().numpy()
    np.savez_compressed(path, ids=ids, masks=masks, scores=scores)
    return torch.tensor(ids), torch.tensor(masks), torch.tensor(scores)


obj_renderer = rendering.Renderer(width=cfg.RENDER_WIDTH, height=cfg.RENDER_HEIGHT)
test_data_dir = datapath / "lmo" / "test"

records = []
t_start = time.time()
for scene_id in sorted(os.listdir(test_data_dir)):
    scene_dir = pjoin(test_data_dir, scene_id)
    if not os.path.isdir(scene_dir):
        continue
    scene_camera_info = json.load(open(pjoin(scene_dir, "scene_camera.json")))
    pose_anno = json.load(open(pjoin(scene_dir, "scene_gt.json")))
    rgb_dir = pjoin(scene_dir, "rgb")
    view_ids = sorted(int(f.split(".")[0]) for f in os.listdir(rgb_dir) if f.endswith(".png"))
    if args.limit == "smoke10":
        view_ids = view_ids[::20][:10]
    elif args.limit == "stride2":
        view_ids = view_ids[::2]
    for view_id in view_ids:
        rgb_file = pjoin(rgb_dir, f"{view_id:06d}.png")
        if args.detection == "gt_mask":
            rcnn_ids, rcnn_masks, rcnn_scores = get_gt_detections(scene_dir, view_id, pose_anno)
        else:
            rcnn_ids, rcnn_masks, rcnn_scores = get_detections(scene_id, view_id, rgb_file)
        if len(rcnn_ids) == 0:
            continue

        view_cam_info = scene_camera_info[str(view_id)]
        view_depth = torch.tensor(
            np.array(Image.open(pjoin(scene_dir, "depth", f"{view_id:06d}.png"))),
            dtype=torch.float32)
        view_depth *= view_cam_info["depth_scale"]
        view_depth *= cfg.MODEL_SCALING
        cam_K = torch.tensor(view_cam_info["cam_K"], dtype=torch.float32).view(3, 3)[None].to(DEVICE)
        view_depth = view_depth.to(DEVICE)
        obj_masks_all = rcnn_masks.to(DEVICE)
        obj_depths_all = view_depth[None] * obj_masks_all

        gt_by_obj = {}
        for gt_obj in pose_anno[str(view_id)]:
            gt_by_obj[int(gt_obj["obj_id"])] = (gt_obj["cam_R_m2c"], gt_obj["cam_t_m2c"])

        for uniq_rcnn_id in torch.unique(rcnn_ids):
            uniq_lmo_id = rcnnIdx_to_lmoIds_dict[uniq_rcnn_id.item()]
            sel = (rcnn_ids == uniq_rcnn_id).to(obj_masks_all.device)
            uniq_obj_mask = obj_masks_all[sel]
            uniq_obj_depth = obj_depths_all[sel]
            uniq_obj_score = rcnn_scores.to(obj_masks_all.device)[sel]
            pixel_count = uniq_obj_mask.view(uniq_obj_mask.size(0), -1).sum(dim=1)
            valid_idx = pixel_count >= 100
            if valid_idx.sum() == 0:
                valid_idx = (pixel_count / pixel_count.max()) >= 0.05
            uniq_obj_mask = uniq_obj_mask[valid_idx]
            uniq_obj_depth = uniq_obj_depth[valid_idx]
            uniq_obj_score = uniq_obj_score[valid_idx]
            try:
                pose_ret = utils.OVE6D_rcnn_full_pose(
                    model_func=model_net, obj_depths=uniq_obj_depth,
                    obj_masks=uniq_obj_mask, obj_rcnn_scores=uniq_obj_score,
                    obj_codebook=object_codebooks[uniq_lmo_id], cam_K=cam_K,
                    config=cfg, device=DEVICE, obj_renderer=obj_renderer)
            except Exception as error:
                records.append({"scene_id": int(scene_id), "im_id": view_id,
                                "obj_id": uniq_lmo_id, "failed": f"{type(error).__name__}: {error}"})
                continue

            def grab(key, as_list=True):
                value = pose_ret.get(key)
                if value is None:
                    return None
                if torch.is_tensor(value):
                    value = value.squeeze().tolist()
                return value if as_list else value

            record = {"scene_id": int(scene_id), "im_id": view_id, "obj_id": uniq_lmo_id,
                      "gt": gt_by_obj.get(uniq_lmo_id),
                      "raw_R": grab("raw_R"), "raw_t": grab("raw_t"),
                      "rawk_errors": grab("rawk_errors"),
                      "rawk_sel_idx": pose_ret.get("rawk_sel_idx")}
            if cfg.USE_ICP:
                record.update({"icp1_R": grab("icp1_R"), "icp1_t": grab("icp1_t"),
                               "icpk_R": grab("icpk_R"), "icpk_t": grab("icpk_t"),
                               "icpk_errors": grab("icpk_errors"),
                               "icpk_sel_idx": pose_ret.get("icpk_sel_idx")})
            records.append(record)
    print(f"scene {scene_id} done, {len(records)} records, {time.time()-t_start:.0f}s",
          flush=True)

payload = {"schema": "ove6d_dose_arm_v1", "arm": args.arm,
           "detection_source": args.detection,
           "config": {"USE_ICP": cfg.USE_ICP, "ICP_max_iterations": cfg.ICP_max_iterations,
                      "ICP_correspondences": cfg.ICP_correspondences,
                      "ICP_neighbors": cfg.ICP_neighbors,
                      "ICP_min_planarity": cfg.ICP_min_planarity,
                      "VP_NUM_TOPK": cfg.VP_NUM_TOPK, "POSE_NUM_TOPK": cfg.POSE_NUM_TOPK,
                      "TRANSLATION_ONLY": bool(args.translation_only)},
           "limit": args.limit, "wall_seconds": time.time() - t_start,
           "record_count": len(records), "records": records}
out = Path(args.output)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(payload) + "\n")
print(json.dumps({"arm": args.arm, "records": len(records),
                  "wall_s": round(time.time() - t_start, 1)}))
