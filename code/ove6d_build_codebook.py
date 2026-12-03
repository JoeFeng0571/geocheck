"""Standalone codebook construction — replicates LMO_RCNN_OVE6D_pipeline.py lines verbatim.

Runs before the MaskRCNN checkpoint arrives (codebooks depend only on the pose model and
the CAD models). The cache lands in the exact directory the official pipeline expects, so
the later full run loads it instead of rebuilding.
"""
import os
import sys
from pathlib import Path
from os.path import join as pjoin

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["EGL_DEVICE_ID"] = "0"

base_path = "/root/autodl-tmp/ove6d_derisk/ove6d"
os.chdir(base_path)
sys.path.append(base_path)

import torch
from lib import network
from dataset import LineMOD_Dataset
from evaluation import utils
from evaluation import config as cfg

DEVICE = torch.device("cuda")
datapath = Path(cfg.DATA_PATH)
eval_dataset = LineMOD_Dataset.Dataset(datapath / "lm")

cfg.DATASET_NAME = "lm"
cfg.RENDER_WIDTH = eval_dataset.cam_width
cfg.RENDER_HEIGHT = eval_dataset.cam_height
cfg.HEMI_ONLY = True

ckpt_file = pjoin(base_path, "checkpoints", "OVE6D_pose_model.pth")
model_net = network.OVE6D().to(DEVICE)
model_net.load_state_dict(torch.load(ckpt_file), strict=True)
model_net.eval()

codebook_saving_dir = pjoin(base_path, "evaluation/object_codebooks",
                            cfg.DATASET_NAME,
                            "zoom_{}".format(cfg.ZOOM_DIST_FACTOR),
                            "views_{}".format(str(cfg.RENDER_NUM_VIEWS)))

object_codebooks = utils.OVE6D_codebook_generation(codebook_dir=codebook_saving_dir,
                                                   model_func=model_net,
                                                   dataset=eval_dataset,
                                                   config=cfg,
                                                   device=DEVICE)
print("codebooks built:", sorted(object_codebooks.keys()))
