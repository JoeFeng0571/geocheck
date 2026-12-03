"""Frozen scene-cluster analysis for the TYO-L external replication."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

import analyze_dexycb_boundary as common
from analyze_dexycb_boundary import bootstrap, paired_sequence_delta, sequence_values, sha256


SEED = 20260720


def direction_summary(values):
    values = np.asarray(list(values), float)
    positive = int(np.sum(values > 0))
    zero = int(np.sum(values == 0))
    negative = int(np.sum(values < 0))
    nonzero = positive + negative
    return {"positive": positive, "zero": zero, "negative": negative,
            "positive_fraction_nonzero": float(positive / nonzero) if nonzero else 0.0,
            "sign_test_one_sided_p": (float(binomtest(positive, nonzero, 0.5,
                                                       alternative="greater").pvalue)
                                      if nonzero else 1.0)}


def analyze(payload):
    if payload.get("schema") != "tyol_external_replication_v1":
        raise ValueError("unexpected TYO-L schema")
    if payload.get("scene_count", 0) < 15:
        raise ValueError("incomplete TYO-L official population")
    if payload.get("outcome_fields_read") is not False:
        raise ValueError("outcome-read flag changed")
    repo = Path(__file__).resolve().parents[1]
    expected = {
        "protocol_sha256": sha256(repo / "PREREG_TYOL_EXTERNAL_REPLICATION_20260720.md"),
        "runner_sha256": sha256(Path(__file__).with_name("run_tyol_replication.py")),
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
            ("dense_overall", "dense", None),
            ("centroid_translation", "centroid", "translation"),
            ("centroid_rotation", "centroid", "rotation"),
            ("covariance_rotation", "covariance", "rotation"),
            ("moment3_rotation", "moment3", "rotation"),
            ("moment4_rotation", "moment4", "rotation"),
            ("moment234_rotation", "moment234", "rotation"),
            ("dense_rotation", "dense", "rotation"),
            ("directed_overall", "directed", None),
            ("heuristic_overall", "task_heuristic", None)):
        metrics[name] = bootstrap(sequence_values(rows, method, task).values(), rng)
    delta_specs = (
        ("dense_minus_centroid_rotation", "dense", "centroid", "rotation"),
        ("dense_minus_covariance_rotation", "dense", "covariance", "rotation"),
        ("dense_minus_moment234_rotation", "dense", "moment234", "rotation"),
        ("dense_minus_heuristic_overall", "dense", "task_heuristic", None),
    )
    deltas, directions = {}, {}
    raw_delta = {}
    for name, first, second, task in delta_specs:
        values = paired_sequence_delta(rows, first, second, task)
        raw_delta[name] = values
        deltas[name] = bootstrap(values.values(), rng)
        directions[name] = direction_summary(values.values())

    refit = metrics["refit_overall"]
    centroid_t = metrics["centroid_translation"]
    centroid_r = metrics["centroid_rotation"]
    dense_r = metrics["dense_rotation"]
    gates = {
        "refit_equivalence": refit.get("ci90", [0, 1])[0] >= 0.45
                             and refit.get("ci90", [0, 1])[1] <= 0.55,
        "translation_simple": centroid_t.get("mean", 0) >= 0.75
                              and centroid_t.get("ci95", [0])[0] > 0.65,
        "rotation_centroid_blind": centroid_r.get("ci90", [0, 1])[0] >= 0.45
                                   and centroid_r.get("ci90", [0, 1])[1] <= 0.55,
        "rotation_dense_sensitive": dense_r.get("mean", 0) >= 0.70
                                    and dense_r.get("ci95", [0])[0] > 0.60,
        "dense_over_centroid": deltas["dense_minus_centroid_rotation"].get("ci95", [0])[0] > 0,
        "coverage": payload.get("qualified_scene_count", 0) >= 15
                    and dense_r.get("n_sequence", 0) >= 15,
    }
    covariance_direction = directions["dense_minus_covariance_rotation"]
    strong_direction = directions["dense_minus_moment234_rotation"]
    replication = (deltas["dense_minus_covariance_rotation"].get("ci95", [0])[0] > 0
                   and covariance_direction["positive_fraction_nonzero"] >= 0.70)
    strong = (deltas["dense_minus_moment234_rotation"].get("ci95", [0])[0] > 0
              and strong_direction["positive_fraction_nonzero"] >= 0.70)
    pair_records = [pair for scene in payload["scenes"] for pair in scene["pairs"]]
    residuals = [pair["background_residual"] for pair in pair_records
                 if "background_residual" in pair]
    reasons = Counter(pair.get("reason", "qualified") for pair in pair_records)
    mechanism = bool(all(gates.values()))
    return {"schema": "tyol_external_replication_analysis_v1",
            "bootstrap_seed": SEED, "bootstrap_repeats": common.REPEATS,
            "metrics": metrics, "deltas": deltas, "directions": directions,
            "primary_gates": gates, "mechanism_overall": mechanism,
            "second_moment_replication_gate": bool(replication),
            "strong_moment_baseline_gate": bool(strong),
            "claim": ("STRONG_MOMENT_INCREMENT" if mechanism and replication and strong
                      else "SECOND_MOMENT_REPLICATION" if mechanism and replication
                      else "MECHANISM_ONLY" if mechanism else "EXTERNAL_GATE_FAILED"),
            "coverage": {"attempted_scenes": payload.get("scene_count", 0),
                         "qualified_scenes": payload.get("qualified_scene_count", 0),
                         "pair_reason_counts": dict(reasons),
                         "background_residual": ({"count": len(residuals),
                                                  "median": float(np.median(residuals)),
                                                  "q90": float(np.quantile(residuals, .90)),
                                                  "max": float(np.max(residuals))}
                                                 if residuals else {"count": 0})}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    result = analyze(payload)
    result["input_sha256"] = sha256(args.input)
    result["analyzer_sha256"] = sha256(Path(__file__))
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
