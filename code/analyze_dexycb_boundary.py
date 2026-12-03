"""Sequence-cluster analysis for the frozen DexYCB boundary experiment."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


SEED = 20260720
REPEATS = 10000
TOLERANCE_ABS = 1e-10
TOLERANCE_REL = 1e-6


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def correctness(score):
    reference, opposed = float(score["reference"]), float(score["opposed"])
    tolerance = TOLERANCE_ABS + TOLERANCE_REL * max(abs(reference), abs(opposed))
    if opposed - reference > tolerance:
        return 1.0
    if abs(opposed - reference) <= tolerance:
        return 0.5
    return 0.0


def sequence_values(rows, method, task=None):
    grouped = defaultdict(list)
    for row in rows:
        if task is None or row["task"] == task:
            grouped[row["sequence"]].append(correctness(row["scores"][method]))
    return {name: float(np.mean(values)) for name, values in grouped.items() if values}


def paired_sequence_delta(rows, first, second, task=None):
    a, b = sequence_values(rows, first, task), sequence_values(rows, second, task)
    names = sorted(set(a) & set(b))
    return {name: a[name] - b[name] for name in names}


def bootstrap(values, rng):
    values = np.asarray(list(values), float)
    if not len(values):
        return {"n_sequence": 0}
    samples = [float(np.mean(values[rng.randint(0, len(values), len(values))]))
               for _ in range(REPEATS)]
    return {"n_sequence": int(len(values)), "mean": float(values.mean()),
            "ci90": np.quantile(samples, [0.05, 0.95]).astype(float).tolist(),
            "ci95": np.quantile(samples, [0.025, 0.975]).astype(float).tolist()}


def object_direction(rows):
    dense = sequence_values(rows, "dense_600", "rotation")
    covariance = sequence_values(rows, "covariance_600", "rotation")
    sequence_object = {row["sequence"]: row["object_id"] for row in rows}
    grouped = defaultdict(list)
    for sequence in sorted(set(dense) & set(covariance)):
        grouped[sequence_object[sequence]].append(dense[sequence] - covariance[sequence])
    eligible = {str(object_id): {"n_sequence": len(values), "mean_delta": float(np.mean(values))}
                for object_id, values in grouped.items() if len(values) >= 3}
    positive = np.mean([row["mean_delta"] > 0 for row in eligible.values()]) if eligible else 0.0
    return {"eligible_objects": eligible, "positive_fraction": float(positive)}


def analyze(payload):
    if payload.get("schema") != "dexycb_external_boundary_v1":
        raise ValueError("unexpected schema")
    if payload.get("subject") != "20201022-subject-10":
        raise ValueError("only the frozen subject-10 population is confirmatory")
    if payload.get("sequence_count") != 100:
        raise ValueError("all 100 frozen subject-10 sequences must be attempted")
    if payload.get("outcome_fields_read") is not False:
        raise ValueError("outcome-read flag must remain false")
    sequence_names = [item.get("sequence") for item in payload.get("sequences", ())]
    if len(sequence_names) != 100 or len(set(sequence_names)) != 100:
        raise ValueError("sequence records must be unique and complete")
    code_dir = Path(__file__).resolve().parent
    root = code_dir.parent
    if payload.get("protocol_sha256") != sha256(
            root / "PREREG_DEXYCB_EXTERNAL_BOUNDARY_20260720.md"):
        raise ValueError("protocol hash mismatch")
    if payload.get("runner_sha256") != sha256(code_dir / "run_dexycb_boundary.py"):
        raise ValueError("runner hash mismatch")
    rows = payload["rows"]
    if any(not np.isfinite(float(value)) for row in rows for score in row["scores"].values()
           for value in score.values()):
        raise ValueError("nonfinite candidate score")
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
        values = sequence_values(rows, method, task)
        metrics[name] = bootstrap(values.values(), rng) if values else {"n_sequence": 0}
    deltas = {}
    for name, first, second, task in (
            ("dense_minus_centroid_rotation", "dense_600", "centroid_600", "rotation"),
            ("dense_minus_covariance_rotation", "dense_600", "covariance_600", "rotation"),
            ("dense_minus_heuristic_overall", "dense_600", "task_heuristic", None)):
        values = paired_sequence_delta(rows, first, second, task)
        deltas[name] = bootstrap(values.values(), rng) if values else {"n_sequence": 0}

    object_result = object_direction(rows)
    camera_records = [camera for item in payload["sequences"] for camera in item.get("cameras", ())]
    raw_support = [count for camera in camera_records for count in camera.get("raw_point_counts", ())]
    camera_robustness = {}
    for camera in sorted({row["camera"] for row in rows}):
        selected = [row for row in rows if row["camera"] == camera]
        camera_robustness[camera] = {
            "dense": bootstrap(sequence_values(selected, "dense_600").values(), rng),
            "task_heuristic": bootstrap(
                sequence_values(selected, "task_heuristic").values(), rng),
        }
    camera_halves = {}
    for name, predicate in (("first_four", lambda index: index < 4),
                            ("last_four", lambda index: index >= 4)):
        selected = [row for row in rows if predicate(int(row["camera_index"]))]
        camera_halves[name] = {
            "dense": bootstrap(sequence_values(selected, "dense_600").values(), rng),
            "task_heuristic": bootstrap(
                sequence_values(selected, "task_heuristic").values(), rng),
        }
    object_robustness = {}
    for object_id in sorted({int(row["object_id"]) for row in rows}):
        selected = [row for row in rows if int(row["object_id"]) == object_id]
        dense_values = sequence_values(selected, "dense_600")
        if dense_values:
            object_robustness[str(object_id)] = bootstrap(dense_values.values(), rng)
    refit = metrics["refit_overall"]
    dense = metrics["dense_overall"]
    centroid_t = metrics["centroid_translation"]
    centroid_r = metrics["centroid_rotation"]
    dense_r = metrics["dense_rotation"]
    primary = {
        "refit_equivalence": (refit.get("ci90", [0, 1])[0] >= 0.45
                              and refit.get("ci90", [0, 1])[1] <= 0.55),
        "dense_sensitivity": (dense.get("mean", 0) >= 0.75
                              and dense.get("ci95", [0])[0] > 0.65),
        "translation_simple": (centroid_t.get("mean", 0) >= 0.75
                               and centroid_t.get("ci95", [0])[0] > 0.65),
        "rotation_boundary": (centroid_r.get("ci90", [0, 1])[0] >= 0.45
                              and centroid_r.get("ci90", [0, 1])[1] <= 0.55
                              and dense_r.get("mean", 0) >= 0.70
                              and dense_r.get("ci95", [0])[0] > 0.60
                              and deltas["dense_minus_centroid_rotation"].get("ci95", [0])[0] > 0),
        "coverage": (payload.get("qualified_sequence_count", 0) >= 30
                     and dense_r.get("n_sequence", 0) >= 20),
    }
    positive = (deltas["dense_minus_covariance_rotation"].get("ci95", [0])[0] > 0
                and object_result["positive_fraction"] >= 0.70)
    return {"schema": "dexycb_external_boundary_analysis_v1", "bootstrap_seed": SEED,
            "bootstrap_repeats": REPEATS, "metrics": metrics, "deltas": deltas,
            "object_direction": object_result, "primary_gates": primary,
            "robustness": {"per_camera": camera_robustness,
                           "camera_halves": camera_halves,
                           "per_object": object_robustness},
            "coverage": {"attempted_sequences": payload["sequence_count"],
                         "motion_qualified": sum(
                             item.get("motion_qualified", False) for item in payload["sequences"]),
                         "fully_qualified": payload.get("qualified_sequence_count", 0),
                         "attempted_cameras": len(camera_records),
                         "qualified_cameras": sum(camera.get("qualified", False)
                                                  for camera in camera_records),
                         "raw_object_support": ({"count": len(raw_support),
                                                 "median": float(np.median(raw_support)),
                                                 "q10": float(np.quantile(raw_support, 0.10)),
                                                 "q90": float(np.quantile(raw_support, 0.90))}
                                                if raw_support else {"count": 0}),
                         "exclusion_reasons": {
                             reason: sum(item.get("reason") == reason for item in payload["sequences"])
                             for reason in sorted({item.get("reason") for item in payload["sequences"]
                                                   if item.get("reason")})}},
            "mechanism_overall": bool(all(primary.values())),
            "dense_positive_method_gate": bool(positive),
            "claim": ("DENSE_INCREMENT" if positive and all(primary.values())
                      else "MECHANISM_ONLY" if all(primary.values()) else "EXTERNAL_GATE_FAILED")}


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
