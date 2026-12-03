"""Descriptive endpoints for the T-LESS RGB-only arm (PROTOCOL_TLESS_RGBONLY_20261025.md, section 4)."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze_dexycb_boundary as common  # noqa: E402
from analyze_dexycb_boundary import bootstrap, paired_sequence_delta, sequence_values  # noqa: E402
from analyze_tless_sam2_sensitivity import SEED, analyze_variant  # noqa: E402


def control_a(rows, frozen_path):
    """Arm A must reproduce the frozen rows' scores (to floating-point precision) and every verdict."""
    frozen = json.loads(Path(frozen_path).read_text(encoding="utf-8"))["rows"]
    index = {(r["scene_id"], tuple(r["pair"]), r["candidate"]): r["scores"] for r in frozen}
    missing, worst, verdicts_differ = 0, 0.0, 0
    for row in rows:
        reference = index.get((row["scene_id"], tuple(row["pair"]), row["candidate"]))
        if reference is None or set(reference) != set(row["scores"]):
            missing += 1
            continue
        for key, frozen_score in reference.items():
            for side in ("reference", "opposed"):
                worst = max(worst, abs(row["scores"][key][side] - frozen_score[side])
                            / max(abs(frozen_score[side]), 1e-12))
            verdicts_differ += common.correctness(row["scores"][key]) != common.correctness(frozen_score)
    return {"rows": len(rows), "frozen_rows": len(frozen), "missing_or_keyset_differs": missing,
            "max_relative_score_difference": worst, "verdicts_differ": int(verdicts_differ),
            "reproduced": missing == 0 and len(rows) == len(frozen) and worst < 1e-9
            and verdicts_differ == 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scores", type=Path)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.scores.read_text(encoding="utf-8"))
    result = {"schema": "tless_rgbonly_analysis_v1", "bootstrap_seed": SEED,
              "bootstrap_repeats": common.REPEATS, "arms": {}}
    for arm, rows in payload["rows_by_variant"].items():
        rng = np.random.RandomState(SEED)
        summary = analyze_variant(rows, rng)
        summary["metrics"]["dense_translation"] = bootstrap(
            sequence_values(rows, "dense_600", "translation").values(), rng)
        reasons, scored = {}, 0
        for record in payload["pair_records"]:
            outcome = record["arms"].get(arm, {})
            if outcome.get("abstained"):
                reasons[outcome["reason"]] = reasons.get(outcome["reason"], 0) + 1
            elif outcome:
                scored += 1
        summary["coverage"] = {"frozen_pairs": len(payload["pair_records"]), "scored_pairs": scored,
                               "abstention_reasons": reasons}
        result["arms"][arm] = summary
    if "A" in payload["rows_by_variant"]:
        result["control_A_frozen_replication"] = control_a(payload["rows_by_variant"]["A"], args.frozen)
    diagnostics = {}
    for name in ("pose_rot_err_deg", "pose_trans_err_cm_dav2", "pose_trans_err_cm_sensor_scale",
                 "gt_baseline_cm", "scale_ratio_dav2_over_sensor", "target_depth_absrel_dav2"):
        values = np.array([r[name] for r in payload["pair_records"] if r.get(name) is not None], float)
        if not len(values):
            continue
        diagnostics[name] = {"median": float(np.median(values)), "p25": float(np.quantile(values, .25)),
                             "p75": float(np.quantile(values, .75)), "max": float(values.max())}
    for arm in payload["rows_by_variant"]:
        residuals = [r["arms"][arm]["background_residual"] for r in payload["pair_records"]
                     if "background_residual" in r["arms"].get(arm, {})]
        if residuals:
            diagnostics[f"background_residual_{arm}"] = {"median": float(np.median(residuals)),
                                                         "frac_le_0.02": float(np.mean(
                                                             np.array(residuals) <= 0.02))}
    result["diagnostics"] = diagnostics
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    table = {arm: {k: round(v["metrics"][k]["mean"], 3) for k in
                   ("dense_rotation", "covariance_rotation", "centroid_rotation",
                    "centroid_translation", "dense_translation")}
             | {"d-cov": round(v["deltas"]["dense_minus_covariance_rotation"]["mean"], 3),
                "pairs": v["coverage"]["scored_pairs"]}
             for arm, v in result["arms"].items()}
    print(json.dumps({"table": table, "control_A": result.get("control_A_frozen_replication"),
                      "diagnostics": diagnostics}, indent=1))


if __name__ == "__main__":
    main()
