"""Off-the-shelf ICP audit of full, restricted, and frozen candidate scoring.

Requires ``simpleicp==2.0.15``. The package supplies the optimizer and supports
fixing selected rigid-body parameters through infinite observation weights.
"""

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from simpleicp import PointCloud, SimpleICP, __version__ as simpleicp_version

from boundary_predictor import estimate_blackbox_mid


def box_surface(rng, points_per_face=120):
    half = np.array([0.12, 0.07, 0.035])
    faces = []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            points = rng.uniform(-half, half, size=(points_per_face, 3))
            points[:, axis] = sign * half[axis]
            faces.append(points)
    return np.vstack(faces)


def yaw(points, degrees):
    angle = np.deg2rad(degrees)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                         [np.sin(angle), np.cos(angle), 0.0],
                         [0.0, 0.0, 1.0]])
    center = points.mean(axis=0)
    return (points - center) @ rotation.T + center


def trimmed_mean(values, fraction=0.2):
    values = np.sort(np.asarray(values, dtype=float))
    keep = max(1, int(np.ceil((1.0 - fraction) * len(values))))
    return float(values[:keep].mean())


def dense_score(left, right):
    left, right = np.asarray(left, float), np.asarray(right, float)
    forward = cKDTree(right).query(left, k=1)[0]
    reverse = cKDTree(left).query(right, k=1)[0]
    return 0.5 * (trimmed_mean(forward) + trimmed_mean(reverse))


def refit(predicted, observed, mode):
    if mode == "frozen":
        return predicted.copy(), np.eye(4)
    weights = ((0.0,) * 6 if mode == "full"
               else (np.inf, np.inf, np.inf, 0.0, 0.0, 0.0))
    icp = SimpleICP()
    icp.add_point_clouds(
        PointCloud(observed, columns=["x", "y", "z"]),
        PointCloud(predicted, columns=["x", "y", "z"]),
    )
    with contextlib.redirect_stdout(io.StringIO()):
        transform, aligned, _, _ = icp.run(
            correspondences=min(500, len(observed)),
            neighbors=16,
            min_planarity=0.1,
            min_change=0.1,
            max_iterations=20,
            rbp_observation_weights=weights,
        )
    return np.asarray(aligned), np.asarray(transform)


def blackbox_mid_audit(source, observed, step_degrees=2.0):
    """Differentiate a fixed held-out residual through the public optimizer."""
    result = {}
    for mode in ("full", "translation_only"):
        def residual(theta):
            aligned, _ = refit(yaw(source, float(theta[0])), observed, mode)
            return (aligned - observed).reshape(-1)

        audit = estimate_blackbox_mid(
            residual,
            theta=np.array([0.0]),
            steps=np.array([step_degrees]),
            switch_tolerance=0.25,
        )
        singular = np.linalg.svd(audit.projected_operator, compute_uv=False)
        result[mode] = {
            "smallest_gain_per_degree": float(singular[-1]),
            "relative_step_disagreement": audit.relative_step_disagreement.tolist(),
            "stable": audit.stable,
            "evaluations": audit.evaluations,
        }
    return result


def run(seed=20260721, include_mid=True):
    rng = np.random.default_rng(seed)
    source = box_surface(rng)
    observed = source + rng.normal(scale=0.0005, size=source.shape)
    candidates = (-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0)
    rows = []
    for degrees in candidates:
        predicted = yaw(source, degrees)
        row = {"yaw_degrees": degrees, "scores": {}, "corrections": {}}
        for mode in ("full", "translation_only", "frozen"):
            aligned, transform = refit(predicted, observed, mode)
            row["scores"][mode] = dense_score(aligned, observed)
            row["corrections"][mode] = transform.tolist()
        rows.append(row)

    def ranking_accuracy(mode):
        correct = next(row["scores"][mode] for row in rows if row["yaw_degrees"] == 0.0)
        outcomes = []
        for row in rows:
            if row["yaw_degrees"] == 0.0:
                continue
            opposed = row["scores"][mode]
            tolerance = 1e-10 + 1e-6 * max(abs(correct), abs(opposed))
            outcomes.append(1.0 if correct < opposed - tolerance
                            else 0.5 if abs(correct - opposed) <= tolerance else 0.0)
        return float(np.mean(outcomes))

    payload = {
        "schema": "offtheshelf_refit_audit_v2",
        "seed": seed,
        "simpleicp_version": simpleicp_version,
        "points": len(source),
        "candidate_yaw_degrees": list(candidates),
        "score": "symmetric_20pct_trimmed_chamfer_after_declared_refit",
        "modes": {
            "full": "simpleicp; all six correction parameters free",
            "translation_only": "simpleicp; rotations fixed to zero, translations free",
            "frozen": "no candidate-dependent correction",
        },
        "rows": rows,
        "ranking_accuracy": {mode: ranking_accuracy(mode)
                             for mode in ("full", "translation_only", "frozen")},
        "score_range": {mode: float(np.ptp([row["scores"][mode] for row in rows]))
                        for mode in ("full", "translation_only", "frozen")},
    }
    if include_mid:
        payload["blackbox_mid"] = {
            "residual": "fixed-correspondence_aligned_minus_observed_xyz",
            "step_degrees": 2.0,
            "modes": blackbox_mid_audit(source, observed),
        }
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = json.dumps(run(args.seed), indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
