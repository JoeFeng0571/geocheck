"""Fresh nonlinear factorial confirmation for the frozen Route-B boundary predictor."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from boundary_predictor import (BoundaryDiagnostics, gauge_ratio, identifiability_gain,
                                predict_boundary)
from geocheck import apply_sim, trimmed_chamfer, umeyama


SEED = 20260720
CALIBRATION_SEED = 20260719
CALIBRATION_SCENES = 96
TASK_MARGIN_TRANSLATION = 0.04
TASK_MARGIN_ROTATION = np.deg2rad(20.0)
OBSERVATION_NULL_SCALE = 0.30
QUALITY_NOISE_MULTIPLIER = {"poor": 0.55, "good": 0.18}
VISIBILITY_GAIN = {"poor": 0.25, "good": 1.0}
FACTOR_LEVELS = {
    "nuisance": ("full_refit", "frozen"),
    "gauge_bound_fraction": (0.1, 0.7),
    "visibility": ("poor", "good"),
    "task": ("translation", "rotation"),
    "reconstruction_quality": ("poor", "good"),
}


def source_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def base_cloud(rng, count=96):
    direction = rng.normal(size=(count, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    radius = rng.uniform(0.65, 1.0, size=(count, 1))
    points = direction * radius * np.array([0.13, 0.075, 0.045])
    # Break every 180-degree mode with an off-axis lobe.
    lobe = rng.normal(size=(count // 4, 3)) * np.array([0.012, 0.010, 0.008])
    lobe += np.array([0.075, 0.035, 0.018])
    points = np.concatenate((points, lobe))
    return points - points.mean(0)


def partial_view(points, rng, retained_fraction=0.72):
    camera = rng.normal(size=3)
    camera /= np.linalg.norm(camera)
    projection = points @ camera
    cutoff = np.quantile(projection, 1.0 - retained_fraction)
    visible = points[projection >= cutoff]
    return visible - visible.mean(0)


def structured_noise(rng, points, sigma):
    # Independent point noise plus a low-rank deformation approximates correlated reconstruction
    # error; centering prevents this component from leaking into the centroid baseline.
    affine = rng.normal(0.0, 0.22 * sigma, size=(3, 3))
    noise = rng.normal(0.0, sigma, points.shape) + points @ affine
    return noise - noise.mean(0)


def rotate(points, angle, center=None):
    center = points.mean(0) if center is None else np.asarray(center, float)
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.array(((cosine, -sine, 0.0),
                         (sine, cosine, 0.0), (0.0, 0.0, 1.0)))
    return (points - center) @ rotation.T + center


def apply_task(points, task, magnitude):
    if task == "translation":
        return points + np.array([magnitude, 0.0, 0.0])
    if task == "rotation":
        return rotate(points, magnitude)
    raise ValueError(f"unknown task: {task}")


def attenuate(reference, transformed, gain):
    return reference + gain * (transformed - reference)


def refit_score(candidate, target, seed):
    scale, rotation, translation = umeyama(candidate, target)
    aligned = apply_sim(scale, rotation, translation, candidate)
    return trimmed_chamfer(aligned, target, cap=None, seed=seed, trim_fraction=0.2)


def scene_geometry(factors, rng):
    base = partial_view(base_cloud(rng), rng)
    task = factors["task"]
    margin = TASK_MARGIN_TRANSLATION if task == "translation" else TASK_MARGIN_ROTATION
    observation_gain = VISIBILITY_GAIN[factors["visibility"]]
    wrong_raw = apply_task(base, task, margin)
    raw_point_signal = float(np.sqrt(np.mean(np.sum((wrong_raw - base) ** 2, axis=1))))
    point_sigma = (QUALITY_NOISE_MULTIPLIER[factors["reconstruction_quality"]]
                   * raw_point_signal)
    return base, margin, observation_gain, point_sigma


def diagnostics_for_cell(factors):
    """Estimate diagnostics without candidate outcomes or success/failure labels."""
    action = np.eye(2)
    nuisance = np.eye(2) if factors["nuisance"] == "full_refit" else np.zeros((2, 1))
    task_basis = np.array([[1.0], [0.0]])
    iota = identifiability_gain(action, nuisance, task_basis)

    task = factors["task"]
    margin = TASK_MARGIN_TRANSLATION if task == "translation" else TASK_MARGIN_ROTATION
    gamma = gauge_ratio(factors["gauge_bound_fraction"] * margin, margin)
    observation_gain = VISIBILITY_GAIN[factors["visibility"]]
    omega = observation_gain / OBSERVATION_NULL_SCALE

    dense_ratios = []
    for calibration_scene in range(CALIBRATION_SCENES):
        seed = CALIBRATION_SEED + calibration_scene + 1009 * list(cell_factors()).index(factors)
        rng = np.random.RandomState(seed)
        base, margin, observation_gain, point_sigma = scene_geometry(factors, rng)
        observed_wrong = attenuate(base, apply_task(base, task, margin), observation_gain)
        signal = float(np.sqrt(np.mean(np.sum((observed_wrong - base) ** 2, axis=1))))
        noise_a = structured_noise(rng, base, point_sigma)
        noise_b = structured_noise(rng, base, point_sigma)
        null_scale = float(np.sqrt(np.mean(np.sum((noise_a - noise_b) ** 2, axis=1))))
        dense_ratios.append(signal / max(null_scale, np.finfo(float).eps))

    simple_ratio = 3.0 if task == "translation" else 0.0
    return BoundaryDiagnostics(
        identifiability_gain=iota,
        gauge_ratio=gamma,
        observation_ratio=omega,
        simple_ratio=simple_ratio,
        dense_ratio=float(np.median(dense_ratios)),
        exact_same_coset=factors["nuisance"] == "full_refit",
    )


def simulate_scene(factors, scene, seed):
    rng = np.random.RandomState(seed)
    base, margin, observation_gain, point_sigma = scene_geometry(factors, rng)
    task = factors["task"]
    source = base + structured_noise(rng, base, point_sigma)
    target = base + structured_noise(rng, base, point_sigma)

    if task == "translation":
        target += np.array([rng.normal(0.0, margin / 3.0),
                            0.0, 0.0])

    gauge_bound = float(factors["gauge_bound_fraction"]) * margin
    gauge_value = gauge_bound * (-1.0 if rng.rand() < 0.5 else 1.0)
    predicted_true_raw = apply_task(source, task, gauge_value)
    predicted_wrong_raw = apply_task(source, task, gauge_value + margin)

    predicted_true = attenuate(source, predicted_true_raw, observation_gain)
    predicted_wrong = attenuate(source, predicted_wrong_raw, observation_gain)

    dense_true = trimmed_chamfer(predicted_true, target, cap=None, seed=seed,
                                 trim_fraction=0.2)
    dense_wrong = trimmed_chamfer(predicted_wrong, target, cap=None, seed=seed,
                                  trim_fraction=0.2)
    simple_true = float(np.linalg.norm(predicted_true.mean(0) - target.mean(0)))
    simple_wrong = float(np.linalg.norm(predicted_wrong.mean(0) - target.mean(0)))

    # The exact group test is deliberately computed on the rigid candidates before observation
    # attenuation; candidate composition cannot change the optimized set.
    refit_true = refit_score(predicted_true_raw, target, seed)
    refit_wrong = refit_score(predicted_wrong_raw, target, seed)
    return {
        "scene": int(scene), "seed": int(seed),
        "scores": {
            "refit": {"reference": refit_true, "opposed": refit_wrong},
            "simple": {"reference": simple_true, "opposed": simple_wrong},
            "dense": {"reference": dense_true, "opposed": dense_wrong},
        },
        "generation": {"observation_gain": observation_gain,
                       "point_sigma": point_sigma, "gauge_value": gauge_value,
                       "visible_point_count": int(len(base))},
    }


def cell_factors():
    keys = tuple(FACTOR_LEVELS)
    for values in itertools.product(*(FACTOR_LEVELS[key] for key in keys)):
        yield dict(zip(keys, values))


def run(scenes_per_cell):
    cells = []
    for cell_index, factors in enumerate(cell_factors()):
        diagnostics = diagnostics_for_cell(factors)
        prediction = predict_boundary(diagnostics)
        rows = []
        for scene in range(scenes_per_cell):
            seed = SEED + cell_index * 100003 + scene
            rows.append(simulate_scene(factors, scene, seed))
        cells.append({"cell": cell_index, "factors": factors,
                      "prediction": prediction.to_dict(), "rows": rows})
    return {
        "schema": "route_b_fresh_factorial_v2",
        "seed_root": SEED,
        "calibration_seed_root": CALIBRATION_SEED,
        "calibration_scenes_per_cell": CALIBRATION_SCENES,
        "scenes_per_cell": scenes_per_cell,
        "factor_levels": FACTOR_LEVELS,
        "predictor_source_sha256": source_hash(Path(__file__).with_name("boundary_predictor.py")),
        "protocol_sha256": source_hash(
            Path(__file__).resolve().parents[1] / "ROUTE_B_PREDICTIVE_BOUNDARY_PREREG_20260719.md"),
        "amendment_sha256": source_hash(
            Path(__file__).resolve().parents[1] / "ROUTE_B_PROTOCOL_AMENDMENT_1_20260719.md"),
        "runner_source_sha256": source_hash(Path(__file__)),
        "cells": cells,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes-per-cell", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.scenes_per_cell < 200:
        raise ValueError("confirmatory run requires at least 200 scenes per cell")
    result = run(args.scenes_per_cell)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"cells": len(result["cells"]),
                      "rows": len(result["cells"]) * args.scenes_per_cell,
                      "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
