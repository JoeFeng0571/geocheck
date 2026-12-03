"""CPU audit of GeoCheck V2 across shape, scale, noise, and error dose.

This is a mechanism audit, not a paper benchmark. Calibration sees only correct/null cases and never
the clean/corrupt mixture or its size.
"""

import argparse
import json

import numpy as np

from geocheck import (
    CertificateConfig,
    apply_T,
    certificate,
    certificate_v2,
    estimate_component_scales,
    fit_certificate_calibration,
)


def se3(yaw, translation):
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = translation
    return T


def rotate_in_place(T, angle, center):
    error = se3(angle, np.zeros(3))
    error[:3, 3] = center - error[:3, :3] @ center
    return error @ T


def scene_spec(seed, n_points=160):
    rng = np.random.RandomState(seed)
    scale = rng.uniform(0.07, 0.16)
    aspect = rng.uniform(1.5, 4.0)
    extent = scale * np.array([aspect, 1.0, rng.uniform(0.55, 1.15)])
    action = se3(rng.uniform(-1.2, 1.2), rng.uniform([-0.3, -0.2, -0.03], [0.3, 0.2, 0.08]))
    noise_scale = rng.choice([0.001, 0.0025, 0.004])
    return extent, action, float(noise_scale)


def sample_cuboid_surface(extent, n_points, rng):
    """Area-weighted independent samples from the six faces of an axis-aligned cuboid."""
    extent = np.asarray(extent, float)
    face_weights = np.array([
        extent[1] * extent[2], extent[1] * extent[2],
        extent[0] * extent[2], extent[0] * extent[2],
        extent[0] * extent[1], extent[0] * extent[1],
    ])
    faces = rng.choice(6, size=n_points, p=face_weights / face_weights.sum())
    points = rng.uniform(-1.0, 1.0, (n_points, 3)) * extent
    for face in range(6):
        selected = faces == face
        axis, sign = face // 2, -1.0 if face % 2 == 0 else 1.0
        points[selected, axis] = sign * extent[axis]
    return points


def observe(extent, action, noise_scale, seed, n_points=160):
    rng = np.random.RandomState(seed)
    # Independent samples reproduce the nearest-neighbour/discretization floor of non-correspondence
    # point maps. Reusing the same physical points would silently turn this into a correspondence test.
    base0 = sample_cuboid_surface(extent, n_points, rng)
    base1 = sample_cuboid_surface(extent, n_points, rng)
    O0 = base0 + rng.normal(scale=noise_scale, size=base0.shape)
    O1 = apply_T(action, base1) + rng.normal(scale=noise_scale, size=base1.shape)
    return O0, O1


def self_consistency_scales(extent, action, noise_scale, seed, config, n_replicates=5):
    null = []
    for replicate in range(n_replicates):
        O0, O1 = observe(extent, action, noise_scale, seed + replicate)
        null.append(certificate_v2(action, O0, O1, config=config))
    return estimate_component_scales(null)


def auroc(negative, positive):
    negative, positive = np.asarray(negative), np.asarray(positive)
    comparison = positive[:, None] - negative[None, :]
    return float(((comparison > 0).sum() + 0.5 * (comparison == 0).sum()) / comparison.size)


def summarize_rate(values):
    values = np.asarray(values, bool)
    n = len(values)
    if not n:
        return {"rate": float("nan"), "wilson_95ci": [float("nan"), float("nan")]}
    p, z = values.mean(), 1.96
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denominator
    radius = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denominator
    return {"rate": float(p), "wilson_95ci": [float(center - radius), float(center + radius)]}


def summarize_decisions(results):
    decided = [result for result in results
               if not result.abstained and result.accepted is not None]
    summary = summarize_rate([not result.accepted for result in decided])
    summary.update({
        "coverage": len(decided) / len(results),
        "abstain_rate": float(np.mean([result.abstained for result in results])),
        "n_decided": len(decided),
        "n_total": len(results),
    })
    return summary


def decided_auroc(rows, clean_key, wrong_key):
    pairs = [row for row in rows
             if not row[clean_key].abstained and not row[wrong_key].abstained
             and row[clean_key].accepted is not None and row[wrong_key].accepted is not None]
    if not pairs:
        return float("nan")
    return auroc([row[clean_key].score for row in pairs],
                 [row[wrong_key].score for row in pairs])


TRANSLATION_DOSES = [0.005, 0.01, 0.02, 0.04, 0.08]
ROTATION_DOSES = [2.0, 5.0, 8.0, 11.0, 15.0, 30.0, 45.0]


def run(n_calibration=210, n_test=350, studentized=True, n_replicates=5,
        correction="bonferroni", trim_fraction=0.1):
    config = CertificateConfig(cap=160, min_points=30, trim_fraction=trim_fraction)
    null = []
    for seed in range(n_calibration):
        extent, action, noise = scene_spec(10_000 + seed)
        scales = (self_consistency_scales(
            extent, action, noise, 100_000 + 10 * seed, config, n_replicates)
                  if studentized else None)
        O0, O1 = observe(extent, action, noise, 200_000 + seed)
        null.append(certificate_v2(
            action, O0, O1, config=config, component_scales=scales))
    calibration = fit_certificate_calibration(
        null, alpha=0.05, correction=correction,
        provenance="oracle_true_action_synthetic")

    rows = []
    for seed in range(n_test):
        extent, action, noise = scene_spec(20_000 + seed)
        scales = (self_consistency_scales(
            extent, action, noise, 300_000 + 10 * seed, config, n_replicates)
                  if studentized else None)
        O0, O1 = observe(extent, action, noise, 400_000 + seed)
        rng = np.random.RandomState(30_000 + seed)
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        translation_dose = float(rng.choice(TRANSLATION_DOSES))
        wrong_translation = action.copy()
        wrong_translation[:3, 3] += direction * translation_dose
        rotation_dose = float(rng.choice(ROTATION_DOSES))
        true_center = action[:3, 3]
        wrong_rotation = rotate_in_place(action, np.deg2rad(rotation_dose), true_center)

        common = dict(calibration=calibration, config=config, component_scales=scales)
        clean = certificate_v2(action, O0, O1, **common)
        trans = certificate_v2(wrong_translation, O0, O1, **common)
        rot = certificate_v2(wrong_rotation, O0, O1, **common)
        rows.append({
            "noise": noise,
            "translation_dose": translation_dose,
            "rotation_dose": rotation_dose,
            "clean_result": clean,
            "translation_result": trans,
            "rotation_result": rot,
            "clean_v2": clean.score,
            "translation_v2": trans.score,
            "rotation_v2": rot.score,
            "clean_legacy": certificate(action, O0, O1, cap=160),
            "translation_legacy": certificate(wrong_translation, O0, O1, cap=160),
            "rotation_legacy": certificate(wrong_rotation, O0, O1, cap=160),
            "clean_centroid": clean.raw["translation"],
            "translation_centroid": trans.raw["translation"],
            "rotation_centroid": rot.raw["translation"],
        })

    output = {
        "protocol": {
            "n_calibration": n_calibration,
            "n_test": n_test,
            "alpha": calibration.alpha,
            "calibration_uses_corrupt_cases": False,
            "calibration_provenance": calibration.provenance,
            "known_corruption_fraction": False,
            "studentized": studentized,
            "self_consistency_replicates": n_replicates if studentized else 0,
            "multiple_test_correction": correction,
            "trim_fraction": trim_fraction,
        },
        "thresholds": {k: float(v) for k, v in calibration.thresholds.items()},
        "clean_false_reject": summarize_decisions([r["clean_result"] for r in rows]),
        "translation_true_reject": summarize_decisions([r["translation_result"] for r in rows]),
        "rotation_true_reject": summarize_decisions([r["rotation_result"] for r in rows]),
        "auroc": {
            "v2_translation": decided_auroc(rows, "clean_result", "translation_result"),
            "v2_rotation": decided_auroc(rows, "clean_result", "rotation_result"),
            "legacy_translation": auroc([r["clean_legacy"] for r in rows],
                                          [r["translation_legacy"] for r in rows]),
            "legacy_rotation": auroc([r["clean_legacy"] for r in rows],
                                       [r["rotation_legacy"] for r in rows]),
            "centroid_translation": auroc([r["clean_centroid"] for r in rows],
                                            [r["translation_centroid"] for r in rows]),
            "centroid_rotation": auroc([r["clean_centroid"] for r in rows],
                                         [r["rotation_centroid"] for r in rows]),
        },
        "rotation_reject_by_dose": {},
        "translation_reject_by_dose": {},
        "legacy_rho1_reject": {
            "translation": summarize_rate([r["translation_legacy"] > 1.0 for r in rows]),
            "rotation": summarize_rate([r["rotation_legacy"] > 1.0 for r in rows]),
        },
        "clean_false_reject_by_noise": {},
    }
    for dose in ROTATION_DOSES:
        subset = [r["rotation_result"] for r in rows if r["rotation_dose"] == dose]
        output["rotation_reject_by_dose"][str(dose)] = summarize_decisions(subset)
    for dose in TRANSLATION_DOSES:
        subset = [r["translation_result"] for r in rows if r["translation_dose"] == dose]
        output["translation_reject_by_dose"][str(dose)] = summarize_decisions(subset)
    for noise in [0.001, 0.0025, 0.004]:
        subset = [r["clean_result"] for r in rows if r["noise"] == noise]
        output["clean_false_reject_by_noise"][str(noise)] = summarize_decisions(subset)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-calibration", type=int, default=210)
    parser.add_argument("--n-test", type=int, default=350)
    parser.add_argument("--no-studentize", action="store_true")
    parser.add_argument("--n-replicates", type=int, default=5)
    parser.add_argument("--correction", choices=["joint", "bonferroni", "none"], default="bonferroni")
    parser.add_argument("--trim-fraction", type=float, default=0.1)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    output = run(args.n_calibration, args.n_test, not args.no_studentize, args.n_replicates,
                 args.correction, args.trim_fraction)
    if args.json:
        print(json.dumps(output, indent=2))
        return
    mode = "per-object studentized" if output["protocol"]["studentized"] else "global raw"
    correction = output["protocol"]["multiple_test_correction"]
    print(f"GeoCheck V2 synthetic audit ({mode}, {correction}; calibration sees only clean/null cases)\n")
    print(f"clean false reject : {output['clean_false_reject']['rate']:.3f}")
    print(f"translation reject: {output['translation_true_reject']['rate']:.3f}")
    print(f"rotation reject   : {output['rotation_true_reject']['rate']:.3f}")
    print(f"legacy rho=1 translation reject: {output['legacy_rho1_reject']['translation']['rate']:.3f}")
    print(f"legacy rho=1 rotation reject   : {output['legacy_rho1_reject']['rotation']['rate']:.3f}")
    print("\nAUROC")
    for name, value in output["auroc"].items():
        print(f"  {name:>22}: {value:.3f}")
    print("\nrotation fixed-threshold reject rate by dose")
    for dose, value in output["rotation_reject_by_dose"].items():
        print(f"  {float(dose):>4.0f} deg: {value['rate']:.3f}")
    print("\ntranslation fixed-threshold reject rate by dose")
    for dose, value in output["translation_reject_by_dose"].items():
        print(f"  {100 * float(dose):>4.1f} cm: {value['rate']:.3f}")
    print("\nclean false-reject rate by reconstruction noise")
    for noise, value in output["clean_false_reject_by_noise"].items():
        print(f"  sigma={noise}: {value['rate']:.3f}")


if __name__ == "__main__":
    main()
