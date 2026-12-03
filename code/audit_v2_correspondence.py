"""Measure how candidate-independent 3D tracking error sets the correspondence-certificate floor."""

import numpy as np

from audit_v2_synthetic import (
    ROTATION_DOSES,
    TRANSLATION_DOSES,
    auroc,
    observe,
    rotate_in_place,
    sample_cuboid_surface,
    scene_spec,
    summarize_decisions,
)
from geocheck import CertificateConfig, certificate_v2, fit_certificate_calibration


COORDINATE_SIGMAS = [0.0013, 0.0032, 0.0065, 0.013, 0.026]
TRACK_PROFILES = {
    "ideal": (1.0, 0.0),
    "moderate": (0.8, 0.1),
    "harsh": (0.6, 0.2),
}


def tracks(extent, action, coordinate_sigma, seed, n_points=80,
           survival_rate=1.0, outlier_fraction=0.0):
    rng = np.random.RandomState(seed)
    physical = sample_cuboid_surface(extent, n_points, rng)
    per_endpoint = coordinate_sigma / np.sqrt(2.0)
    source = physical + rng.normal(scale=per_endpoint, size=physical.shape)
    target = (action[:3, :3] @ physical.T).T + action[:3, 3]
    target += rng.normal(scale=per_endpoint, size=physical.shape)
    keep_count = max(1, int(round(survival_rate * n_points)))
    keep = rng.choice(n_points, keep_count, replace=False)
    source, target = source[keep], target[keep]
    outlier_count = int(round(outlier_fraction * keep_count))
    if outlier_count:
        outlier_index = rng.choice(keep_count, outlier_count, replace=False)
        wrong_physical = sample_cuboid_surface(extent, outlier_count, rng)
        target[outlier_index] = ((action[:3, :3] @ wrong_physical.T).T + action[:3, 3]
                                 + rng.normal(scale=per_endpoint,
                                              size=(outlier_count, 3)))
    endpoint_error = np.linalg.norm(
        ((action[:3, :3] @ source.T).T + action[:3, 3]) - target, axis=1)
    return source, target, endpoint_error


def evaluate_sigma(coordinate_sigma, profile="ideal", n_calibration=80, n_test=140):
    survival_rate, outlier_fraction = TRACK_PROFILES[profile]
    config = CertificateConfig(cap=160, trim_fraction=0.1)
    null, measured_errors = [], []
    for seed in range(n_calibration):
        extent, action, reconstruction_noise = scene_spec(50_000 + seed)
        O0, O1 = observe(extent, action, reconstruction_noise, 60_000 + seed)
        source, target, endpoint_error = tracks(
            extent, action, coordinate_sigma, 70_000 + seed,
            survival_rate=survival_rate, outlier_fraction=outlier_fraction)
        measured_errors.extend(endpoint_error.tolist())
        null.append(certificate_v2(
            action, O0, O1, config=config, correspondences=(source, target)))
    calibration = fit_certificate_calibration(
        null, alpha=0.05, components=("correspondence",), correction="none",
        provenance=f"oracle_true_action_synthetic_tracker_{profile}")

    clean_scores, translation_scores, rotation_scores = [], [], []
    clean_reject, translation_rows, rotation_rows = [], [], []
    for seed in range(n_test):
        extent, action, reconstruction_noise = scene_spec(80_000 + seed)
        O0, O1 = observe(extent, action, reconstruction_noise, 90_000 + seed)
        source, target, endpoint_error = tracks(
            extent, action, coordinate_sigma, 100_000 + seed,
            survival_rate=survival_rate, outlier_fraction=outlier_fraction)
        measured_errors.extend(endpoint_error.tolist())
        rng = np.random.RandomState(110_000 + seed)
        translation_dose = float(rng.choice(TRANSLATION_DOSES))
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        wrong_translation = action.copy()
        wrong_translation[:3, 3] += translation_dose * direction
        rotation_dose = float(rng.choice(ROTATION_DOSES))
        wrong_rotation = rotate_in_place(
            action, np.deg2rad(rotation_dose), action[:3, 3])
        common = dict(
            O0=O0, O1_welded=O1, config=config, calibration=calibration,
            correspondences=(source, target))
        clean = certificate_v2(action, **common)
        translation = certificate_v2(wrong_translation, **common)
        rotation = certificate_v2(wrong_rotation, **common)
        clean_scores.append(clean.score)
        translation_scores.append(translation.score)
        rotation_scores.append(rotation.score)
        clean_reject.append(clean)
        translation_rows.append((translation_dose, translation))
        rotation_rows.append((rotation_dose, rotation))

    by_translation = {
        dose: summarize_decisions([result for value, result in translation_rows if value == dose])
        for dose in TRANSLATION_DOSES
    }
    by_rotation = {
        dose: summarize_decisions([result for value, result in rotation_rows if value == dose])
        for dose in ROTATION_DOSES
    }
    return {
        "coordinate_sigma": coordinate_sigma,
        "measured_endpoint_error": float(np.median(measured_errors)),
        "measured_endpoint_p90": float(np.quantile(measured_errors, 0.9)),
        "profile": profile,
        "survival_rate": survival_rate,
        "outlier_fraction": outlier_fraction,
        "false_reject": summarize_decisions(clean_reject),
        "translation_auroc": auroc(clean_scores, translation_scores),
        "rotation_auroc": auroc(clean_scores, rotation_scores),
        "translation_reject": by_translation,
        "rotation_reject": by_rotation,
    }


def first_resolved(rates, target=0.9):
    for dose, summary in rates.items():
        if summary["rate"] >= target:
            return dose
    return None


def main():
    print("Candidate-independent correspondence audit")
    print("Reported error is the measured median 3D endpoint error, not a Gaussian parameter.\n")
    print(f"{'profile':>8} | {'med/p90':>14} | {'cov':>4} | {'FPR':>5} | {'AUC-t':>5} | {'AUC-r':>5} | {'trans@90%':>10} | {'rot@90%':>8}")
    for profile in TRACK_PROFILES:
        for coordinate_sigma in COORDINATE_SIGMAS:
            result = evaluate_sigma(coordinate_sigma, profile)
            translation_resolution = first_resolved(result["translation_reject"])
            rotation_resolution = first_resolved(result["rotation_reject"])
            trans_text = "none" if translation_resolution is None else f"{100 * translation_resolution:.1f} cm"
            rot_text = "none" if rotation_resolution is None else f"{rotation_resolution:.0f} deg"
            fpr = result["false_reject"]
            error_text = (f"{1000 * result['measured_endpoint_error']:.1f}/"
                          f"{1000 * result['measured_endpoint_p90']:.1f}mm")
            print(f"{profile:>8} | {error_text:>14} | "
                  f"{fpr['coverage']:>4.2f} | {fpr['rate']:>5.3f} | "
                  f"{result['translation_auroc']:>5.3f} | {result['rotation_auroc']:>5.3f} | "
                  f"{trans_text:>10} | {rot_text:>8}")


if __name__ == "__main__":
    main()
