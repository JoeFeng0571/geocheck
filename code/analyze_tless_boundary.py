"""Frozen scene-cluster analysis for the T-LESS external boundary experiment."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

import analyze_dexycb_boundary as common
from analyze_dexycb_boundary import (bootstrap, paired_sequence_delta, sequence_values, sha256)


SEED = 20260720


def object_direction(rows):
    result = {}
    for object_id in sorted({int(row["object_id"]) for row in rows}):
        selected = [row for row in rows if int(row["object_id"]) == object_id]
        dense = sequence_values(selected, "dense_600", "rotation")
        covariance = sequence_values(selected, "covariance_600", "rotation")
        scenes = sorted(set(dense) & set(covariance))
        if len(scenes) >= 3:
            values = [dense[scene] - covariance[scene] for scene in scenes]
            result[str(object_id)] = {"n_sequence": len(scenes),
                                      "mean_delta": float(np.mean(values))}
    positive = np.mean([item["mean_delta"] > 0 for item in result.values()]) if result else 0.0
    return {"eligible_objects": result, "positive_fraction": float(positive)}


def analyze(payload):
    if payload.get("schema") != "tless_external_boundary_v1" or payload.get("scene_count") != 20:
        raise ValueError("unexpected or incomplete T-LESS population")
    if payload.get("outcome_fields_read") is not False:
        raise ValueError("outcome-read flag changed")
    repo = Path(__file__).resolve().parents[1]
    expected = {
        "protocol_sha256": sha256(repo / "PREREG_TLESS_EXTERNAL_BOUNDARY_20260720.md"),
        "amendment_sha256": sha256(repo / "PREREG_TLESS_AMENDMENT_1_20260720.md"),
        "runner_sha256": sha256(Path(__file__).with_name("run_tless_boundary.py")),
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"frozen hash mismatch: {key}")
    rows = payload["rows"]
    if any(not np.isfinite(float(value)) for row in rows for score in row["scores"].values()
           for value in score.values()):
        raise ValueError("nonfinite score")
    rng = np.random.RandomState(SEED)
    metrics = {}
    for name, method, task in (
            ("refit_overall", "candidate_refit", None),
            ("dense_overall", "dense_600", None),
            ("centroid_translation", "centroid_600", "translation"),
            ("centroid_rotation", "centroid_600", "rotation"),
            ("dense_rotation", "dense_600", "rotation"),
            ("covariance_rotation", "covariance_600", "rotation"),
            ("heuristic_overall", "task_heuristic", None),
            ("dense_300_overall", "dense_300", None),
            ("directed_overall", "directed_600", None)):
        metrics[name] = bootstrap(sequence_values(rows, method, task).values(), rng)
    deltas = {}
    for name, first, second, task in (
            ("dense_minus_centroid_rotation", "dense_600", "centroid_600", "rotation"),
            ("dense_minus_covariance_rotation", "dense_600", "covariance_600", "rotation"),
            ("dense_minus_heuristic_overall", "dense_600", "task_heuristic", None)):
        deltas[name] = bootstrap(paired_sequence_delta(rows, first, second, task).values(), rng)
    object_result = object_direction(rows)
    refit, dense = metrics["refit_overall"], metrics["dense_overall"]
    centroid_t, centroid_r = metrics["centroid_translation"], metrics["centroid_rotation"]
    dense_r = metrics["dense_rotation"]
    gates = {
        "refit_equivalence": refit.get("ci90", [0, 1])[0] >= 0.45
                             and refit.get("ci90", [0, 1])[1] <= 0.55,
        "dense_sensitivity": dense.get("mean", 0) >= 0.75
                             and dense.get("ci95", [0])[0] > 0.65,
        "translation_simple": centroid_t.get("mean", 0) >= 0.75
                              and centroid_t.get("ci95", [0])[0] > 0.65,
        "rotation_boundary": centroid_r.get("ci90", [0, 1])[0] >= 0.45
                             and centroid_r.get("ci90", [0, 1])[1] <= 0.55
                             and dense_r.get("mean", 0) >= 0.70
                             and dense_r.get("ci95", [0])[0] > 0.60
                             and deltas["dense_minus_centroid_rotation"].get("ci95", [0])[0] > 0,
        "coverage": payload.get("qualified_scene_count", 0) >= 15
                    and dense_r.get("n_sequence", 0) >= 15,
    }
    positive = (deltas["dense_minus_covariance_rotation"].get("ci95", [0])[0] > 0
                and object_result["positive_fraction"] >= 0.70)
    pair_records = [pair for scene in payload["scenes"] for pair in scene["pairs"]]
    residuals = [pair["background_residual"] for pair in pair_records
                 if "background_residual" in pair]
    reasons = Counter(pair.get("reason", "qualified") for pair in pair_records)
    delta_values = list(paired_sequence_delta(rows, "dense_600", "covariance_600",
                                               "rotation").values())
    loo = [float(np.mean(delta_values[:i] + delta_values[i + 1:]))
           for i in range(len(delta_values))] if len(delta_values) > 1 else []
    mechanism = bool(all(gates.values()))
    return {"schema": "tless_external_boundary_analysis_v1", "bootstrap_seed": SEED,
            "bootstrap_repeats": common.REPEATS, "metrics": metrics, "deltas": deltas,
            "object_direction": object_result, "primary_gates": gates,
            "mechanism_overall": mechanism, "dense_positive_method_gate": bool(positive),
            "claim": ("DENSE_INCREMENT" if mechanism and positive else
                      "MECHANISM_ONLY" if mechanism else "EXTERNAL_GATE_FAILED"),
            "coverage": {"attempted_scenes": 20,
                         "qualified_scenes": payload.get("qualified_scene_count", 0),
                         "pair_reason_counts": dict(reasons),
                         "background_residual": ({"count": len(residuals),
                                                  "median": float(np.median(residuals)),
                                                  "q90": float(np.quantile(residuals, 0.90)),
                                                  "max": float(np.max(residuals))}
                                                 if residuals else {"count": 0})},
            "leave_one_scene_out_dense_minus_covariance_rotation": {
                "count": len(loo), "min": float(min(loo)) if loo else None,
                "max": float(max(loo)) if loo else None}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    result = analyze(payload)
    result["input_sha256"] = sha256(args.input)
    result["analyzer_sha256"] = sha256(Path(__file__))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
