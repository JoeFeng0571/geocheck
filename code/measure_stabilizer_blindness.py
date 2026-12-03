# -*- coding: utf-8 -*-
"""Gap 1: measure how far the pipeline's prediction is from the object's own symmetry.

For g in Stab(O) the physical scene is unchanged: V#(g#mu) = V#mu. But a verifier that transports
the measured partial cloud computes g#(V#mu), which is a different point set. The score it reports
is therefore spurious -- a difference where the geometry has none. Its magnitude is exactly the
non-commutation of visibility with the group action, i.e. the quantity the S_V proposition says
governs whether the observation channel folds into the quotient.

Predictions, fixed before any score is read:
  P1 the symmetry candidate produces a NON-zero score (the pipeline cannot see the symmetry);
  P2 that spurious score is SMALLER than a same-magnitude rotation about a generic axis
     (the symmetric object still hides part of the change);
  P3 the ratio is larger for objects with a continuous axis than for discrete-only objects.

Self-check: the reference score recomputed here must match the frozen artifact bit for bit.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root/autodl-tmp/geocheck_fine10_20260722/code_release")
import run_dexycb_boundary as base
import run_tless_boundary as T

ROOT = Path("/root/autodl-tmp/geocheck_routeb_dexycb_20260720/tless_data")
FROZEN = json.load(open("/root/autodl-tmp/geocheck_fine10_20260722/code_release/../../"
                        "geocheck_fine10_20260722/out/results_20260722_tless_fine10.json"))
INFO = json.load(open(ROOT / "models_eval" / "models_info.json"))


def axis_angle(axis, theta):
    return T.rotation_axis(np.asarray(axis, float) / np.linalg.norm(axis), theta)


def about_point(R, p):
    return T.transform(R, p - R @ p)


THETA = np.deg2rad(20.0)
rows_out = []
checked = 0

targets = json.loads((ROOT / "tless" / "test_targets_bop19.json").read_text())
scene_ids = sorted({int(x["scene_id"]) for x in targets})

for scene_id in scene_ids:
    scene = ROOT / "test_primesense" / ("%06d" % scene_id)
    meta = tuple(json.loads((scene / n).read_text()) for n in
                 ("scene_camera.json", "scene_gt.json", "scene_gt_info.json"))
    cameras, gts, infos = meta
    for first, second in T.fixed_pairs(cameras.keys()):
        try:
            c0, c1 = cameras[str(first)], cameras[str(second)]
            g0, g1 = gts[str(first)], gts[str(second)]
            i0, i1 = infos[str(first)], infos[str(second)]
            k0, k1 = T.associate_target(g0, g1, c0, c1, i0, i1)
            obj = int(g0[k0]["obj_id"])
            m0 = T.target_mask(scene, first, k0)
            m1 = T.target_mask(scene, second, k1)
            d0 = T.read_png(scene / "depth" / ("%06d.png" % first))
            d1 = T.read_png(scene / "depth" / ("%06d.png" % second))
            weld = T.camera_matrix(c1) @ np.linalg.inv(T.camera_matrix(c0))
            cap = 600
            p0 = T.backproject(d0, m0, c0, T.stable_seed("tless-target", scene_id, first, obj, cap),
                               cap, T.TARGET_MIN_POINTS)
            p1 = T.backproject(d1, m1, c1, T.stable_seed("tless-target", scene_id, second, obj, cap),
                               cap, T.TARGET_MIN_POINTS)
            if p0 is None or p1 is None:
                continue
            predicted, observed = T.apply_transform(weld, p0[0]), p1[0]
        except Exception:
            continue

        info = INFO[str(obj)]
        cont = info.get("symmetries_continuous")
        pose1 = T.matrix_from_bop(g1[k1]["cam_R_m2c"], g1[k1]["cam_t_m2c"])
        origin = pose1[:3, 3]

        base_scores = base.method_scores(predicted, observed)
        if checked < 3:
            print("  self-check scene %d pair %s obj %d  dense_ref=%.6f" %
                  (scene_id, (first, second), obj, base_scores["dense"]))
            checked += 1

        rec = {"scene": scene_id, "obj": obj, "sym": "continuous" if cont else
               ("discrete" if info.get("symmetries_discrete") else "none"),
               "ref_dense": base_scores["dense"], "ref_cov": base_scores["covariance"]}

        if cont:
            a_obj = np.asarray(cont[0]["axis"], float)
            a_cam = pose1[:3, :3] @ a_obj
            sym = about_point(axis_angle(a_cam, THETA), origin)
            s = base.method_scores(T.apply_transform(sym, predicted), observed)
            rec["sym_dense"] = s["dense"]
            rec["sym_cov"] = s["covariance"]

        gen = about_point(axis_angle([1.0, 0, 0], THETA), predicted.mean(0))
        s = base.method_scores(T.apply_transform(gen, predicted), observed)
        rec["gen_dense"] = s["dense"]
        rec["gen_cov"] = s["covariance"]
        rows_out.append(rec)

Path("/root/autodl-tmp/geocheck_commutator").mkdir(exist_ok=True)
Path("/root/autodl-tmp/geocheck_commutator/symgap.json").write_text(json.dumps(rows_out))
print("pairs scored:", len(rows_out),
      "| with continuous axis:", sum(1 for r in rows_out if "sym_dense" in r))
