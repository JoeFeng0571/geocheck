#!/usr/bin/env python3
"""
Noise floor + premise gates, before any primary endpoint is computed.

The Amendment-1 ladder check returned |traj300[30] - run30_final| = 1.99e-05, which is ~600x the
float32 machine epsilon at that magnitude. Two possibilities:
  (a) reading the ladder off one trajectory is not equivalent to separate runs -> Amendment 1 void;
  (b) the whole pipeline is nondeterministic at ~2e-5 per run, in which case separate runs differ by
      the same amount and the amendment is fine -- but the frozen tie threshold of 1e-6 is not.
Repeating an identical candidate distinguishes them. Whatever the answer, the tie threshold must be
at least the measured run-to-run spread, or "collapse" cannot be told from GPU jitter.
"""
import json, os, sys
from pathlib import Path
import numpy as np, torch

sys.argv = [sys.argv[0]] + sys.argv[1:]
ALIGNPOSE = os.environ.get("ALIGNPOSE", "/root/autodl-tmp/alignpose")
sys.path.insert(0, ALIGNPOSE)
for sub in ("src/external/bop_toolkit", "src/external/dinov2", "src/external/pixloc"):
    sys.path.insert(0, os.path.join(ALIGNPOSE, sub))
os.chdir(ALIGNPOSE)

sys.path.insert(0, "/root/autodl-tmp")
from alignpose_collapse import (  # noqa: E402
    score_candidate, gt_to_world, perturbations, NUM_ITERS,
)
from foundpose.utils import logging, misc as misc_util  # noqa: E402
from src.utils_multiview.opts import RefineOpts  # noqa: E402
from src.utils_multiview.datasets.object_dataset import make_object_dataset  # noqa: E402
from src.utils_multiview.datasets.scene_dataset import make_scene_dataset  # noqa: E402
from src.utils_multiview.pipeline.refinement_pipeline import MultiviewPoseRefiner  # noqa: E402

OBJS = [1, 2, 3, 4, 5, 6, 7]
REPEATS = 3

logger = logging.get_logger(level=logging.WARNING)
dev = "cuda" if torch.cuda.is_available() else "cpu"
opts = RefineOpts(
    input_path="", version="noise_v1", repre_version="repre_v1", object_dataset="tless",
    extractor_name="dinov2_version=vitl14-reg_stride=14_facet=token_layer=18_logbin=0_norm=1",
    grid_cell_size=14.0, crop_size=(420, 420), crop_rel_pad=0.2,
    loss_fn="scaled_barron(-5, 0.5)", num_iters=NUM_ITERS, nms=False,
    vis_results=False, debug=False)

od = make_object_dataset(dataset_name="tless")
od.object_ids = [o for o in od.object_ids if o in OBJS]
od.load_representations(repre_version="repre_v1", device=dev)
sd = make_scene_dataset(dataset_name="tless", logger=logger); sd.load()
refiner = MultiviewPoseRefiner(opts=opts, object_database=od, device=dev, logger=logger,
                               timer=misc_util.Timer(enabled=False))

root = Path(os.environ.get("BOP_PATH", "/root/autodl-tmp/bop_std")) / "tless"
perts = perturbations()
out = {"repeats": REPEATS, "cases": []}

done = 0
for scene in sd:
    sdir = root / "test_primesense" / f"{scene.scene_id:06d}"
    gt = json.loads((sdir / "scene_gt.json").read_text())
    cams = json.loads((sdir / "scene_camera.json").read_text())
    im = str(scene.views[0].image_id)
    if im not in gt or im not in cams:
        continue
    for inst in gt[im]:
        oid = int(inst["obj_id"])
        if oid not in OBJS:
            continue
        R, t = gt_to_world(np.array(inst["cam_R_m2c"], float).reshape(3, 3),
                           np.array(inst["cam_t_m2c"], float).reshape(3), cams[im])

        # (1) run-to-run spread on an IDENTICAL candidate
        trajs = []
        for _ in range(REPEATS):
            tr, failed, nv = score_candidate(refiner, scene, oid, R, t)
            if failed:
                break
            trajs.append(tr)
        if len(trajs) < REPEATS:
            continue
        L = min(len(x) for x in trajs)
        arr = np.array([x[:L] for x in trajs])
        spread = {f"i{i}": float(arr[:, min(i, L - 1)].max() - arr[:, min(i, L - 1)].min())
                  for i in (0, 5, 30, 120, 300)}

        # (2) premise 2: does refinement reduce its own objective?
        conv = float(arr[0, -1] < arr[0, 0])

        # (3) premise 3: is there signal BEFORE optimization? (smallest rotation only)
        small = [p for p in perts if p["mode"] == "rot" and p["mag"] == 5.0]
        pre_wins, post_wins, n = 0.0, 0.0, 0
        for p in small:
            R_op, t_op = p["R"] @ R, t + p["t"]
            tr_op, failed, _ = score_candidate(refiner, scene, oid, R_op, t_op)
            if failed:
                continue
            n += 1
            pre_wins += 1.0 if arr[0, 0] < tr_op[0] else 0.0
            i30r, i30o = min(30, L - 1), min(30, len(tr_op) - 1)
            post_wins += 1.0 if arr[0, i30r] < tr_op[i30o] else 0.0

        out["cases"].append(dict(scene_id=scene.scene_id, group_id=scene.group_id, object_id=oid,
                                 n_views=nv, spread=spread, converged=conv,
                                 n_small=n, pre_acc=pre_wins / max(n, 1),
                                 post_acc=post_wins / max(n, 1),
                                 cost_initial=float(arr[0, 0]), cost_final=float(arr[0, -1])))
        print(json.dumps(out["cases"][-1]), flush=True)
        done += 1
    if done >= 4:
        break

sp = [c["spread"]["i30"] for c in out["cases"]]
out["summary"] = dict(
    n_cases=len(out["cases"]),
    max_spread_i30=float(np.max(sp)) if sp else None,
    median_spread_i30=float(np.median(sp)) if sp else None,
    converged_frac=float(np.mean([c["converged"] for c in out["cases"]])) if out["cases"] else None,
    pre_acc_mean=float(np.mean([c["pre_acc"] for c in out["cases"]])) if out["cases"] else None,
    post_acc_mean=float(np.mean([c["post_acc"] for c in out["cases"]])) if out["cases"] else None,
)
Path("/root/autodl-tmp/ap_noise.json").write_text(json.dumps(out, indent=1))
print("\n=== SUMMARY ==="); print(json.dumps(out["summary"], indent=1))
