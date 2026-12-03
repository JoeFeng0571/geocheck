"""Descriptive endpoints E1-E3 for the T-LESS SAM2 mask-deprivileged sensitivity arm.

Reuses the frozen scene-cluster bootstrap machinery (`analyze_dexycb_boundary`) under the
protocol-fixed seed 20260721. Deliberately produces NO gates, thresholds, or pass/fail
labels (protocol section 0: endpoints are descriptive). The frozen GT-arm reference values
are quoted verbatim from the frozen analysis artifact for side-by-side display only.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import analyze_dexycb_boundary as common
from analyze_dexycb_boundary import bootstrap, paired_sequence_delta, sequence_values, sha256


SEED = 20260721
FROZEN_REFERENCE = {"dense_rotation": {"mean": 0.950, "ci95": [0.919, 0.978]},
                    "dense_minus_covariance_rotation": {"mean": 0.0875,
                                                        "ci95": [0.059, 0.119]}}


def analyze_variant(rows, rng):
    metrics = {}
    for name, method, task in (
            ("dense_rotation", "dense_600", "rotation"),
            ("covariance_rotation", "covariance_600", "rotation"),
            ("centroid_rotation", "centroid_600", "rotation"),
            ("dense_overall", "dense_600", None),
            ("centroid_translation", "centroid_600", "translation")):
        metrics[name] = bootstrap(sequence_values(rows, method, task).values(), rng)
    deltas = {}
    for name, first, second, task in (
            ("dense_minus_covariance_rotation", "dense_600", "covariance_600", "rotation"),
            ("dense_minus_centroid_rotation", "dense_600", "centroid_600", "rotation")):
        values = paired_sequence_delta(rows, first, second, task)
        deltas[name] = bootstrap(values.values(), rng)
        deltas[name]["scene_directions"] = {
            "positive": int(sum(v > 0 for v in values.values())),
            "zero": int(sum(v == 0 for v in values.values())),
            "negative": int(sum(v < 0 for v in values.values()))}
    return {"metrics": metrics, "deltas": deltas,
            "scene_count": len(sequence_values(rows, "dense_600", "rotation"))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scores", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.scores.read_text(encoding="utf-8"))
    if payload.get("schema") != "tless_sam2_arm_v1":
        raise ValueError("unexpected scores schema")

    result = {"schema": "tless_sam2_sensitivity_analysis_v1", "bootstrap_seed": SEED,
              "bootstrap_repeats": common.REPEATS,
              "frozen_gt_reference": FROZEN_REFERENCE, "variants": {}}
    for variant, rows in payload["rows_by_variant"].items():
        rng = np.random.RandomState(SEED)
        result["variants"][variant] = analyze_variant(rows, rng)

    reasons = {}
    scored = 0
    for record in payload["pair_records"]:
        if record.get("abstained"):
            reasons[record.get("reason", "unknown")] = \
                reasons.get(record.get("reason", "unknown"), 0) + 1
        else:
            raw = record.get("variants", {}).get("raw", {})
            if raw.get("abstained"):
                reasons[f"raw:{raw.get('reason', 'unknown')}"] = \
                    reasons.get(f"raw:{raw.get('reason', 'unknown')}", 0) + 1
            else:
                scored += 1
    result["coverage"] = {"frozen_qualified_pairs": 79, "scored_pairs_raw": scored,
                          "abstention_reasons": reasons}
    result["input_sha256"] = sha256(args.scores)
    result["analyzer_sha256"] = sha256(Path(__file__))
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    print(json.dumps({"coverage": result["coverage"],
                      "raw": result["variants"]["raw"]["deltas"]
                      ["dense_minus_covariance_rotation"],
                      "raw_dense_rotation": result["variants"]["raw"]["metrics"]
                      ["dense_rotation"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
