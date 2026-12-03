"""Preregistered analysis for the OVE6D dose-response experiment.

Endpoints (PREREG_OVE6D_DEGRADATION_20260720.md):
  P1  hypothesis-spread (max-min, std of `icpk_errors`) vs dose — predicted monotone down;
  P2  raw-topk spread — the dose-invariant anchor;
  P3  translation-only repair retains spread near the raw level;
  P4  ADD(-S)@0.1d recall of the selected pose per arm, both directions reported;
  P4b (icpk - icp1) accuracy: what post-ICP selection adds, predicted to shrink.

Pose convention: records store the model-frame rotation as returned by the pipeline; the
official BOP export applies R -> C^T (X R) C with C = diag(-1,1,1), X = Rot_x(pi), and
t -> 1000 t (mm). Replicated here exactly (verified against `config.POSE_TO_BOP`).

Cluster unit: object (8 clusters), 10,000-replicate bootstrap, seed 20260720; per-image
bootstrap reported as sensitivity. Symmetric objects (eggbox 10, glue 11) use ADD-S.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

SEED = 20260720
REPEATS = 10000
SYMMETRIC = {10, 11}
_C = np.diag([-1.0, 1.0, 1.0])
_X = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])  # Rot_x(pi)


def to_bop(R):
    return _C.T @ (_X @ np.asarray(R, float)) @ _C


def load_models(models_dir):
    import trimesh
    info = json.loads((Path(models_dir) / "models_info.json").read_text())
    models = {}
    for obj_id in (1, 5, 6, 8, 9, 10, 11, 12):
        mesh = trimesh.load(Path(models_dir) / f"obj_{obj_id:06d}.ply", process=False)
        vertices = np.asarray(mesh.vertices, float)
        if len(vertices) > 2000:
            vertices = vertices[np.linspace(0, len(vertices) - 1, 2000).astype(int)]
        models[obj_id] = (vertices, float(info[str(obj_id)]["diameter"]))
    return models


def add_metric(R_est, t_est_m, gt, obj_id, models):
    """ADD (or ADD-S for symmetric objects) in mm; None when GT or estimate is missing."""
    if gt is None or R_est is None:
        return None
    vertices, _ = models[obj_id]
    R_gt = np.asarray(gt[0], float).reshape(3, 3)
    t_gt = np.asarray(gt[1], float).reshape(3)
    P_gt = vertices @ R_gt.T + t_gt
    P_est = vertices @ to_bop(R_est).T + np.asarray(t_est_m, float).reshape(3) * 1000.0
    if obj_id in SYMMETRIC:
        return float(cKDTree(P_est).query(P_gt, k=1)[0].mean())
    return float(np.linalg.norm(P_est - P_gt, axis=1).mean())


def spread(vector):
    """Spread over FINITE hypothesis scores only (Amendment 2 rule 1).

    A post-ICP hypothesis that renders an empty mask scores +inf (zero denominator in the
    released statistic) and can never be selected. Fewer than two finite entries -> the
    detection abstains from the spread endpoint and is counted separately.
    """
    if vector is None:
        return None
    v = np.asarray(vector, float)
    if v.ndim == 0:
        return None
    finite = v[np.isfinite(v)]
    n_nonfinite = int(len(v) - len(finite))
    if len(finite) < 2:
        return {"abstain": True, "n_nonfinite": n_nonfinite, "n_total": int(len(v))}
    return {"abstain": False, "range": float(finite.max() - finite.min()),
            "std": float(finite.std()), "n_nonfinite": n_nonfinite,
            "n_total": int(len(v))}


def cluster_bootstrap(per_object, rng):
    values = np.array([np.mean(v) for v in per_object.values() if len(v)])
    if not len(values):
        return {"n_cluster": 0}
    samples = [float(np.mean(values[rng.randint(0, len(values), len(values))]))
               for _ in range(REPEATS)]
    return {"n_cluster": int(len(values)), "mean": float(values.mean()),
            "ci95": [float(np.percentile(samples, 2.5)),
                     float(np.percentile(samples, 97.5))]}


def analyze_arm(path, models):
    payload = json.loads(Path(path).read_text())
    per_obj = {"spread_range": {}, "spread_std": {}, "raw_spread_range": {},
               "icpk_correct": {}, "icp1_correct": {}, "raw_correct": {},
               "sel_changed": {}}
    failed = 0
    n_spread_abstain = n_spread_total = 0
    n_nonfinite = n_hyp_total = 0
    for record in payload["records"]:
        if "failed" in record:
            failed += 1
            continue
        obj = record["obj_id"]
        vertices, diameter = models[obj]
        for key in per_obj:
            per_obj[key].setdefault(obj, [])
        s = spread(record.get("icpk_errors"))
        if s:
            n_spread_total += 1
            n_nonfinite += s["n_nonfinite"]
            n_hyp_total += s["n_total"]
            if s["abstain"]:
                n_spread_abstain += 1
            else:
                per_obj["spread_range"][obj].append(s["range"])
                per_obj["spread_std"][obj].append(s["std"])
        rs = spread(record.get("rawk_errors"))
        if rs and not rs["abstain"]:
            per_obj["raw_spread_range"][obj].append(rs["range"])
        for prefix, bucket in (("icpk", "icpk_correct"), ("icp1", "icp1_correct"),
                               ("raw", "raw_correct")):
            if record.get(f"{prefix}_R") is not None:
                add = add_metric(record[f"{prefix}_R"], record[f"{prefix}_t"],
                                 record.get("gt"), obj, models)
                if add is not None:
                    per_obj[bucket][obj].append(float(add <= 0.1 * diameter))
        if record.get("icpk_sel_idx") is not None and record.get("rawk_sel_idx") is not None:
            per_obj["sel_changed"][obj].append(
                float(record["icpk_sel_idx"] != record["rawk_sel_idx"]))
    rng = np.random.RandomState(SEED)
    abstain_rate = (n_spread_abstain / n_spread_total) if n_spread_total else 0.0
    out = {"arm": payload["arm"], "config": payload["config"], "failed": failed,
           "detection_source": payload.get("detection_source"),
           "records": payload["record_count"], "wall_seconds": payload["wall_seconds"],
           "nonfinite": {  # Amendment 2 rule 2: reported endpoint in its own right
               "hypothesis_fraction": (n_nonfinite / n_hyp_total) if n_hyp_total else 0.0,
               "spread_abstain_rate": abstain_rate,
               "underpowered": bool(abstain_rate > 0.25)}}
    for key, data in per_obj.items():
        out[key] = cluster_bootstrap(data, rng)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    models = load_models(args.models_dir)
    arms = {}
    for path in sorted(args.arms_dir.glob("*.json")):
        result = analyze_arm(path, models)
        arms[result["arm"]] = result

    # dose ordering for P1 monotonicity (icpk arms only, by (iters, corr))
    dose_arms = sorted((a for a in arms.values()
                        if a["config"]["USE_ICP"] and not a["config"]["TRANSLATION_ONLY"]),
                       key=lambda a: (a["config"]["ICP_max_iterations"],
                                      a["config"]["ICP_correspondences"]))
    p1 = [{"arm": a["arm"], "iters": a["config"]["ICP_max_iterations"],
           "corr": a["config"]["ICP_correspondences"],
           "spread_range": a["spread_range"], "icpk_add": a["icpk_correct"],
           "icp1_add": a["icp1_correct"],
           "selection_value_add": (a["icpk_correct"].get("mean", np.nan)
                                   - a["icp1_correct"].get("mean", np.nan))}
          for a in dose_arms]
    means = [row["spread_range"].get("mean") for row in p1 if row["spread_range"].get("mean") is not None]
    monotone_down = all(b <= a + 1e-12 for a, b in zip(means, means[1:])) if len(means) > 1 else None
    result = {"schema": "ove6d_dose_analysis_v1", "seed": SEED, "arms": arms,
              "p1_dose_ordering": p1, "p1_monotone_down": monotone_down}
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"arms": list(arms), "p1_monotone_down": monotone_down}, indent=2))


if __name__ == "__main__":
    main()
