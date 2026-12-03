"""Falsification gate for a candidate-independent held-out GLRT reference.

The synthetic protocol uses independent surface samples in the two frames.  T_star is estimated once
from anchor clouds by a candidate-independent global yaw search, then frozen.  T_star and all proposed
actions are compared only on held-out clouds.  No success examples calibrate the ratio-one boundary.
"""
import argparse
import json

import numpy as np

from audit_v2_synthetic import (
    ROTATION_DOSES,
    TRANSLATION_DOSES,
    observe,
    rotate_in_place,
    scene_spec,
)
from geocheck import apply_T, trimmed_chamfer


def se3_yaw(angle, center0, center1):
    c, s = np.cos(angle), np.sin(angle)
    transform = np.eye(4)
    transform[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    transform[:3, 3] = center1 - transform[:3, :3] @ center0
    return transform


def fit_yaw_once(anchor0, anchor1, trim_fraction=0.1):
    """Global coarse-to-fine yaw fit, independent of every candidate action."""
    center0, center1 = anchor0.mean(0), anchor1.mean(0)
    centered0, centered1 = anchor0 - center0, anchor1 - center1

    def loss(angle):
        transform = se3_yaw(angle, np.zeros(3), np.zeros(3))
        return trimmed_chamfer(
            apply_T(transform, centered0), centered1, cap=90, seed=0,
            trim_fraction=trim_fraction)

    coarse = np.deg2rad(np.arange(-180.0, 180.0, 5.0))
    coarse_loss = np.asarray([loss(angle) for angle in coarse])
    best = coarse[int(np.argmin(coarse_loss))]
    fine = best + np.deg2rad(np.arange(-5.0, 5.01, 0.5))
    fine_loss = np.asarray([loss(angle) for angle in fine])
    return se3_yaw(fine[int(np.argmin(fine_loss))], center0, center1)


def auc(negative, positive):
    negative, positive = np.asarray(negative, float), np.asarray(positive, float)
    difference = positive[:, None] - negative[None, :]
    return float((np.count_nonzero(difference > 0) +
                  0.5 * np.count_nonzero(difference == 0)) / difference.size)


def rate(values):
    return float(np.mean(values)) if len(values) else None


def run(n_test=350, trim_fraction=0.1):
    rows = []
    for seed in range(n_test):
        extent, action, noise = scene_spec(50_000 + seed)
        O0, O1 = observe(extent, action, noise, 600_000 + seed)
        rng = np.random.RandomState(700_000 + seed)
        index0, index1 = rng.permutation(len(O0)), rng.permutation(len(O1))
        cut0, cut1 = len(O0) // 2, len(O1) // 2
        anchor0, held0 = O0[index0[:cut0]], O0[index0[cut0:]]
        anchor1, held1 = O1[index1[:cut1]], O1[index1[cut1:]]
        fitted = fit_yaw_once(anchor0, anchor1, trim_fraction)

        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        translation_dose = float(rng.choice(TRANSLATION_DOSES))
        wrong_translation = action.copy()
        wrong_translation[:3, 3] += direction * translation_dose
        rotation_dose = float(rng.choice(ROTATION_DOSES))
        wrong_rotation = rotate_in_place(
            action, np.deg2rad(rotation_dose), apply_T(action, held0).mean(0))

        def loss(transform):
            return trimmed_chamfer(
                apply_T(transform, held0), held1, cap=90, seed=1,
                trim_fraction=trim_fraction)

        reference_loss = loss(fitted)
        true_loss = loss(action)
        translation_loss = loss(wrong_translation)
        rotation_loss = loss(wrong_rotation)
        radius = float(np.sqrt(np.mean(np.sum((held0 - held0.mean(0)) ** 2, axis=1))))
        rows.append({
            "noise": noise,
            "translation_dose": translation_dose,
            "rotation_dose": rotation_dose,
            "reference_loss": reference_loss,
            "true_ratio": true_loss / max(reference_loss, 1e-12),
            "translation_ratio": translation_loss / max(reference_loss, 1e-12),
            "rotation_ratio": rotation_loss / max(reference_loss, 1e-12),
            "true_excess_over_radius": (true_loss - reference_loss) / max(radius, 1e-12),
            "translation_excess_over_radius": (
                translation_loss - reference_loss) / max(radius, 1e-12),
            "rotation_excess_over_radius": (
                rotation_loss - reference_loss) / max(radius, 1e-12),
        })

    thresholds = (1.0, 1.02, 1.05, 1.1, 1.25)
    output = {
        "protocol": {
            "n_test": n_test,
            "candidate_independent_fit": True,
            "fit_split": "random 50% anchors",
            "score_split": "disjoint 50% held-out",
            "success_calibration": False,
            "trim_fraction": trim_fraction,
        },
        "auroc": {
            "translation_ratio": auc(
                [row["true_ratio"] for row in rows],
                [row["translation_ratio"] for row in rows]),
            "rotation_ratio": auc(
                [row["true_ratio"] for row in rows],
                [row["rotation_ratio"] for row in rows]),
            "translation_excess": auc(
                [row["true_excess_over_radius"] for row in rows],
                [row["translation_excess_over_radius"] for row in rows]),
            "rotation_excess": auc(
                [row["true_excess_over_radius"] for row in rows],
                [row["rotation_excess_over_radius"] for row in rows]),
        },
        "threshold_sweep": {},
        "translation_by_dose": {},
        "rotation_by_dose": {},
        "reference_loss": {
            "median": float(np.median([row["reference_loss"] for row in rows])),
            "q90": float(np.quantile([row["reference_loss"] for row in rows], 0.9)),
        },
    }
    for threshold in thresholds:
        output["threshold_sweep"][str(threshold)] = {
            "clean_false_reject": rate([
                row["true_ratio"] > threshold for row in rows]),
            "translation_reject": rate([
                row["translation_ratio"] > threshold for row in rows]),
            "rotation_reject": rate([
                row["rotation_ratio"] > threshold for row in rows]),
        }
    for dose in TRANSLATION_DOSES:
        subset = [row for row in rows if row["translation_dose"] == dose]
        output["translation_by_dose"][str(dose)] = {
            "ratio_gt_1": rate([row["translation_ratio"] > 1.0 for row in subset]),
            "ratio_gt_1_05": rate([row["translation_ratio"] > 1.05 for row in subset]),
        }
    for dose in ROTATION_DOSES:
        subset = [row for row in rows if row["rotation_dose"] == dose]
        output["rotation_by_dose"][str(dose)] = {
            "ratio_gt_1": rate([row["rotation_ratio"] > 1.0 for row in subset]),
            "ratio_gt_1_05": rate([row["rotation_ratio"] > 1.05 for row in subset]),
        }
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-test", type=int, default=350)
    parser.add_argument("--trim-fraction", type=float, default=0.1)
    parser.add_argument("--output", default="audit_v3_glrt_synthetic_results.json")
    args = parser.parse_args()
    output = run(args.n_test, args.trim_fraction)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
    print("Candidate-independent held-out GLRT synthetic gate")
    print("AUROC", output["auroc"])
    for threshold, values in output["threshold_sweep"].items():
        print(f"ratio>{threshold}: FPR {values['clean_false_reject']:.3f}, "
              f"T {values['translation_reject']:.3f}, R {values['rotation_reject']:.3f}")
    print("rotation dose @ ratio>1 / >1.05")
    for dose, values in output["rotation_by_dose"].items():
        print(f"  {float(dose):>4.0f} deg: {values['ratio_gt_1']:.3f} / "
              f"{values['ratio_gt_1_05']:.3f}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
