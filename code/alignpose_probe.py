#!/usr/bin/env python3
"""Probe AlignPose's actual API before running the collapse experiment. Reads nothing scored."""
import os, sys, json, inspect
import numpy as np, torch

ALIGNPOSE = os.environ.get("ALIGNPOSE", "/root/autodl-tmp/alignpose")
sys.path.insert(0, ALIGNPOSE)
for sub in ("src/external/bop_toolkit", "src/external/dinov2", "src/external/pixloc"):
    sys.path.insert(0, os.path.join(ALIGNPOSE, sub))

from foundpose.utils import logging, structs, misc
from src.utils_multiview.opts import RefineOpts
from src.utils_multiview.datasets.object_dataset import make_object_dataset
from src.utils_multiview.datasets.scene_dataset import make_scene_dataset
from src.utils_multiview.processing.view_processor import ViewProcessor
from src.utils_multiview.data import prediction_utils

log = logging.get_logger(level=logging.WARNING)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev, "| BOP_PATH:", os.environ.get("BOP_PATH"))

print("\n=== 1. structs.RigidTransform signature ===")
print(inspect.signature(structs.RigidTransform.__init__) if hasattr(structs.RigidTransform, "__init__") else structs.RigidTransform)
print("fields:", getattr(structs.RigidTransform, "__dataclass_fields__", "n/a"))

print("\n=== 2. ViewProcessor.__call__ signature ===")
print(inspect.signature(ViewProcessor.__call__))

print("\n=== 3. camera->world conversion (defines the refiner's frame) ===")
for nm in ("df_camera_to_world_poses", "df_world_to_camera_poses"):
    fn = getattr(prediction_utils, nm, None)
    if fn:
        print(f"--- {nm} ---")
        print(inspect.getsource(fn))

print("\n=== 4. object representations ===")
od = make_object_dataset(dataset_name="tless")
try:
    od.load_representations(repre_version="repre_v1", device=dev)
    ok = sorted(od.objects.keys())
    print("loaded object ids:", ok)
except Exception as e:
    print("FAILED to load representations:", type(e).__name__, e)

print("\n=== 5. scene dataset grouping ===")
sd = make_scene_dataset(dataset_name="tless", logger=log)
sd.load()
print("camera_im_size:", dict(sd.camera_im_size))
print("n view groups:", len(sd.grouping) if sd.grouping is not None else "None")
for i, sc in enumerate(sd):
    print(f"  scene_id={sc.scene_id} group_id={sc.group_id} n_views={len(sc.views)} "
          f"views={[(v.camera_id, v.image_id) for v in sc.views][:6]}")
    cam = sc.views[0].camera
    print("   view0 camera attrs:", [a for a in dir(cam) if not a.startswith('_')][:14])
    for a in ("R_world_from_cam", "t_world_from_cam", "T_world_from_eye", "extrinsics"):
        if hasattr(cam, a):
            print(f"   camera.{a} =", np.asarray(getattr(cam, a)).round(4).tolist())
    if i >= 1:
        break

print("\n=== 6. does scene_gt line up with these image_ids? ===")
from pathlib import Path
root = Path(os.environ.get("BOP_PATH", "/root/autodl-tmp/bop_std")) / "tless"
for sc in sd:
    p = root / "test_primesense" / f"{sc.scene_id:06d}" / "scene_gt.json"
    pc = root / "test_primesense" / f"{sc.scene_id:06d}" / "scene_camera.json"
    print("scene", sc.scene_id, "gt exists:", p.is_file(), "| scene_camera exists:", pc.is_file())
    if p.is_file():
        gt = json.loads(p.read_text())
        ims = [str(v.image_id) for v in sc.views]
        print("  view image_ids:", ims[:6], "| present in scene_gt:", [i in gt for i in ims][:6])
        k = ims[0] if ims[0] in gt else next(iter(gt))
        print(f"  scene_gt['{k}'] objs:", [o["obj_id"] for o in gt[k]])
        print("  inst0 keys:", list(gt[k][0].keys()))
    if pc.is_file():
        cams = json.loads(pc.read_text())
        k = next(iter(cams))
        print(f"  scene_camera['{k}'] keys:", list(cams[k].keys()))
    break
print("\nPROBE OK")
