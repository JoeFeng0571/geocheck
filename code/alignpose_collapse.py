#!/usr/bin/env python3
"""
Does AlignPose's post-refinement selector collapse?

Protocol: PREREG_ALIGNPOSE_COLLAPSE_20260725.md (SHA-256 4dfa0ce4...) + Amendment 1.
AlignPose is used UNMODIFIED at commit acbd76da8d4845d197769b8b92e91c6b18785541; this script only
calls its public objects. The quantity under test is the scalar its own NMS ranks by:

    s(T) = 1 - mean_views L_FEC( refine_SE3(T) )
    refinement_pipeline.py:103,182,234  ->  nms_3d_base.py:54-61,106-108

run_mv_refinement exposes the whole per-iteration cost trajectory, so one run at num_iters=300
yields the pre-refine arm (i=0), the released operating point (i=30) and the ladder.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ALIGNPOSE = os.environ.get("ALIGNPOSE", "/root/autodl-tmp/alignpose")
sys.path.insert(0, ALIGNPOSE)
for sub in ("src/external/bop_toolkit", "src/external/dinov2", "src/external/pixloc"):
    sys.path.insert(0, os.path.join(ALIGNPOSE, sub))
# scene_dataset resolves data/bop_test_targets/... relative to the repo root
os.chdir(ALIGNPOSE)

from foundpose.utils import logging, misc, structs, misc as misc_util  # noqa: E402
from src.utils_multiview.opts import RefineOpts  # noqa: E402
from src.utils_multiview.datasets.object_dataset import make_object_dataset  # noqa: E402
from src.utils_multiview.datasets.scene_dataset import make_scene_dataset  # noqa: E402
from src.utils_multiview.pipeline.refinement_pipeline import MultiviewPoseRefiner  # noqa: E402

# ---------------------------------------------------------------- frozen protocol constants
LADDER = [0, 5, 30, 120, 300]          # i=0 pre-refine, i=30 released config
NUM_ITERS = 300
ROT_DEG = [5.0, 10.0, 20.0]            # about world x and y, through the object centre
TRA_CM = [0.5, 2.0, 4.0]               # along world x, y, z
TIE_EPS = 1e-6
BOOT_SEED = 20260725
BOOT_N = 10000


def rodrigues(axis, deg):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    th = np.deg2rad(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def perturbations():
    """Frozen candidate set. Amendment 1: world frame, not camera frame."""
    out = []
    for deg in ROT_DEG:
        for ax, nm in ((( 1, 0, 0), "x"), ((0, 1, 0), "y")):
            for sgn in (+1, -1):
                out.append(dict(mode="rot", mag=deg, axis=nm, sign=sgn,
                                R=rodrigues(ax, sgn * deg), t=np.zeros(3)))
    for cm in TRA_CM:
        for i, nm in enumerate("xyz"):
            for sgn in (+1, -1):
                t = np.zeros(3); t[i] = sgn * cm * 10.0   # BOP poses are in millimetres
                out.append(dict(mode="tra", mag=cm, axis=nm, sign=sgn, R=np.eye(3), t=t))
    return out


def apply_perturbation(R, t, p):
    """Rotation is about the object's own centre, so the centre is left fixed."""
    return p["R"] @ R, t + p["t"]


def gt_to_world(R_m2c, t_m2c, cam):
    """
    BOP GT is model-to-camera; the refiner's pose is model-to-world
    (prediction_utils.df_camera_to_world_poses: T_cm = inv(T_wc) @ T_wm).
    T-LESS scene_camera.json supplies cam_R_w2c / cam_t_w2c.
    """
    R_w2c = np.array(cam["cam_R_w2c"], float).reshape(3, 3)
    t_w2c = np.array(cam["cam_t_w2c"], float).reshape(3)
    R_c2w = R_w2c.T
    t_c2w = -R_c2w @ t_w2c
    return R_c2w @ R_m2c, R_c2w @ t_m2c + t_c2w


def score_candidate(refiner, scene, object_id, R, t, num_iters=NUM_ITERS):
    """
    Reproduces refine_object_pose's view processing (refinement_pipeline.py:130-166) so the
    per-iteration trajectory stays reachable, then calls AlignPose's own refinement unchanged.
    """
    cand_object = refiner.object_database.objects[object_id]
    pose_wm = structs.ObjectPose(R=np.asarray(R, float), t=np.asarray(t, float).reshape(3))

    per_view_info = {}
    for view in scene.views:
        virtual_camera, query, template, failed = refiner.view_processor(
            cand_object=cand_object,
            object_pose_wm=misc.get_rigid_matrix(pose_wm),
            view=view,
        )
        if not failed:
            per_view_info[(view.camera_id, view.image_id)] = dict(
                virtual_camera=virtual_camera, query=query, template=template)

    if not per_view_info:
        return None, True, 0

    n_views = len(per_view_info)
    virtual_cameras = [v["virtual_camera"] for v in per_view_info.values()]
    templates = [v["template"] for v in per_view_info.values()]
    queries = [v["query"] for v in per_view_info.values()]

    from src.utils_multiview.refinement import featuremetric_refiner_wrapper
    _, failed, costs = featuremetric_refiner_wrapper.refine_multiview_wrapper(
        initial_pose_wm=pose_wm, templates=templates, queries=queries,
        cameras=virtual_cameras, num_iter=num_iters, loss_fn=refiner.opts.loss_fn,
    )
    if failed:
        return None, True, n_views

    traj = [float(torch.mean(torch.as_tensor(c)).item()) for c in costs]
    return traj, False, n_views


def tie_aware(s_ref, s_opp):
    """Higher score is better (s = 1 - loss). Reference should win."""
    if abs(s_ref - s_opp) < TIE_EPS:
        return 0.5
    return 1.0 if s_ref > s_opp else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--max-scenes", type=int, default=0, help="0 = all")
    ap.add_argument("--groups-per-scene", type=int, default=1,
                    help="groups within one scene share the object and are not independent samples")
    ap.add_argument("--repre-version", default="repre_v1")
    ap.add_argument("--out", default="/root/autodl-tmp/alignpose_collapse_raw.json")
    ap.add_argument("--verify-ladder", action="store_true",
                    help="Amendment 1 check: rerun one candidate at num_iters=30")
    args = ap.parse_args()

    logger = logging.get_logger(level=logging.WARNING)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    opts = RefineOpts(
        input_path="", version="collapse_v1", repre_version=args.repre_version,
        object_dataset="tless",
        extractor_name="dinov2_version=vitl14-reg_stride=14_facet=token_layer=18_logbin=0_norm=1",
        grid_cell_size=14.0, crop_size=(420, 420), crop_rel_pad=0.2,
        loss_fn="scaled_barron(-5, 0.5)", num_iters=NUM_ITERS,
        nms=False, vis_results=False, debug=False,
    )

    object_dataset = make_object_dataset(dataset_name="tless")
    # Representations exist only for the objects built on 2026-07-22 (Amendment 1 scope note).
    # load_representations() otherwise walks all 30 T-LESS ids and dies on the first missing one.
    object_dataset.object_ids = [o for o in object_dataset.object_ids if o in args.objects]
    print("loading representations for objects:", object_dataset.object_ids, flush=True)
    object_dataset.load_representations(repre_version=args.repre_version, device=device)
    scene_dataset = make_scene_dataset(dataset_name="tless", logger=logger)
    scene_dataset.load()

    refiner = MultiviewPoseRefiner(opts=opts, object_database=object_dataset, device=device,
                                   logger=logger, timer=misc_util.Timer(enabled=False))

    bop_root = Path(os.environ.get("BOP_PATH", "/root/autodl-tmp/bop_std")) / "tless"
    perts = perturbations()
    rows, n_failed, t0 = [], 0, time.time()
    verified = None

    seen_groups = {}
    for si, scene in enumerate(scene_dataset):
        if args.max_scenes and len(seen_groups) > args.max_scenes:
            break
        seen_groups.setdefault(scene.scene_id, 0)
        if seen_groups[scene.scene_id] >= args.groups_per_scene:
            continue
        seen_groups[scene.scene_id] += 1
        sdir = bop_root / "test_primesense" / f"{scene.scene_id:06d}"
        gt_path, cam_path = sdir / "scene_gt.json", sdir / "scene_camera.json"
        if not (gt_path.is_file() and cam_path.is_file()):
            continue
        scene_gt = json.loads(gt_path.read_text())
        scene_cam = json.loads(cam_path.read_text())
        first_im = str(scene.views[0].image_id)
        if first_im not in scene_gt or first_im not in scene_cam:
            continue

        for inst in scene_gt[first_im]:
            oid = int(inst["obj_id"])
            if oid not in args.objects:
                continue
            R_gt, t_gt = gt_to_world(
                np.array(inst["cam_R_m2c"], float).reshape(3, 3),
                np.array(inst["cam_t_m2c"], float).reshape(3),
                scene_cam[first_im],
            )

            ref_traj, ref_failed, nv = score_candidate(refiner, scene, oid, R_gt, t_gt)
            if ref_failed:
                n_failed += 1
                rows.append(dict(scene_id=scene.scene_id, group_id=scene.group_id, object_id=oid,
                                 role="reference", failed=True))
                continue

            if args.verify_ladder and verified is None:
                t30, f30, _ = score_candidate(refiner, scene, oid, R_gt, t_gt, num_iters=30)
                if not f30:
                    verified = dict(traj300_at_30=ref_traj[min(30, len(ref_traj) - 1)],
                                    run30_final=t30[-1],
                                    abs_diff=abs(ref_traj[min(30, len(ref_traj) - 1)] - t30[-1]))
                    print("[amendment-1 check]", json.dumps(verified))

            for p in perts:
                R_op, t_op = apply_perturbation(R_gt, t_gt, p)
                op_traj, op_failed, _ = score_candidate(refiner, scene, oid, R_op, t_op)
                if op_failed:
                    n_failed += 1
                    rows.append(dict(scene_id=scene.scene_id, group_id=scene.group_id,
                                     object_id=oid, role="opposed", mode=p["mode"],
                                     mag=p["mag"], axis=p["axis"], sign=p["sign"], failed=True))
                    continue
                rec = dict(scene_id=scene.scene_id, group_id=scene.group_id, object_id=oid,
                           mode=p["mode"], mag=p["mag"], axis=p["axis"], sign=p["sign"],
                           n_views=nv, failed=False)
                for i in LADDER:
                    ir = min(i, len(ref_traj) - 1)
                    io = min(i, len(op_traj) - 1)
                    rec[f"s_ref_i{i}"] = 1.0 - ref_traj[ir]
                    rec[f"s_opp_i{i}"] = 1.0 - op_traj[io]
                rows.append(rec)

        print(f"[{time.time()-t0:7.1f}s] scene {scene.scene_id} group {scene.group_id}: "
              f"{len(rows)} rows, {n_failed} failed", flush=True)

    out = dict(
        protocol_sha256="4dfa0ce47bb153853eba8b7ea498464cac94424af1092ffade43a595719801ee",
        alignpose_commit="acbd76da8d4845d197769b8b92e91c6b18785541",
        ladder=LADDER, num_iters=NUM_ITERS, tie_eps=TIE_EPS,
        rot_deg=ROT_DEG, tra_cm=TRA_CM, objects=args.objects,
        amendment_1_ladder_check=verified,
        n_failed=n_failed, rows=rows,
    )
    Path(args.out).write_text(json.dumps(out))
    print("wrote", args.out, len(rows), "rows;", n_failed, "failed refinements")
    print("SHA-256", hashlib.sha256(Path(args.out).read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
