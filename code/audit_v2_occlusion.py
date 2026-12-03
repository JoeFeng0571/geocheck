"""Compare symmetric and observation-directed certificate profiles under partial visibility."""

import numpy as np

from audit_v2_synthetic import decided_auroc, observe, rotate_in_place, scene_spec, summarize_decisions
from geocheck import CertificateConfig, certificate_v2, fit_certificate_calibration


PROFILES = {
    "symmetric-all": ("symmetric", 0.0, ("translation", "rotation", "geometry")),
    "observation-all": ("observation", 0.0, ("translation", "rotation", "geometry")),
    "observation-visible": ("observation", 0.0, ("rotation", "geometry")),
    "observation-visible-trim10": ("observation", 0.1, ("rotation", "geometry")),
}


def occlude(points, fraction, seed):
    if fraction <= 0.0:
        return points
    rng = np.random.RandomState(seed)
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    projection = points @ direction
    keep = projection <= np.quantile(projection, 1.0 - fraction)
    return points[keep]


def evaluate_profile(name, n_calibration=150, n_test=210):
    mode, trim, components = PROFILES[name]
    config = CertificateConfig(
        cap=160, min_points=30, residual_mode=mode, trim_fraction=trim)
    null = []
    for seed in range(n_calibration):
        extent, action, noise = scene_spec(120_000 + seed)
        O0, O1 = observe(extent, action, noise, 130_000 + seed)
        fraction = float(np.random.RandomState(140_000 + seed).choice([0.0, 0.2, 0.4]))
        O1 = occlude(O1, fraction, 150_000 + seed)
        null.append(certificate_v2(action, O0, O1, config=config))
    calibration = fit_certificate_calibration(
        null, alpha=0.05, components=components, correction="bonferroni",
        provenance="oracle_true_action_synthetic_occlusion")

    rows = []
    for seed in range(n_test):
        extent, action, noise = scene_spec(160_000 + seed)
        O0, O1 = observe(extent, action, noise, 170_000 + seed)
        fraction = float(np.random.RandomState(180_000 + seed).choice([0.0, 0.2, 0.4]))
        O1 = occlude(O1, fraction, 190_000 + seed)
        wrong_translation = action.copy()
        wrong_translation[:3, 3] += [0.04, 0.0, 0.0]
        wrong_rotation = rotate_in_place(action, np.deg2rad(30.0), action[:3, 3])
        common = dict(O0=O0, O1_welded=O1, config=config, calibration=calibration)
        clean = certificate_v2(action, **common)
        translation = certificate_v2(wrong_translation, **common)
        rotation = certificate_v2(wrong_rotation, **common)
        rows.append((fraction, clean, translation, rotation))
    keyed_rows = [{"clean": row[1], "translation": row[2], "rotation": row[3]} for row in rows]
    return {
        "false_reject": summarize_decisions([row[1] for row in rows]),
        "translation_reject": summarize_decisions([row[2] for row in rows]),
        "rotation_reject": summarize_decisions([row[3] for row in rows]),
        "translation_auroc": decided_auroc(keyed_rows, "clean", "translation"),
        "rotation_auroc": decided_auroc(keyed_rows, "clean", "rotation"),
        "fpr_by_occlusion": {
            fraction: summarize_decisions([clean for f, clean, _, _ in rows if f == fraction])
            for fraction in [0.0, 0.2, 0.4]
        },
    }


def main():
    print("Partial-visibility profile audit (null calibration includes unlabeled mask perturbations)\n")
    print(f"{'profile':>27} | {'FPR':>5} | {'T@4cm':>6} | {'R@30deg':>7} | {'AUC-t':>5} | {'AUC-r':>5}")
    for name in PROFILES:
        result = evaluate_profile(name)
        print(f"{name:>27} | {result['false_reject']['rate']:>5.3f} | "
              f"{result['translation_reject']['rate']:>6.3f} | {result['rotation_reject']['rate']:>7.3f} | "
              f"{result['translation_auroc']:>5.3f} | {result['rotation_auroc']:>5.3f}")
        print(" " * 29 + "FPR at 0/20/40%: " + "/".join(
            f"{result['fpr_by_occlusion'][fraction]['rate']:.3f}" for fraction in [0.0, 0.2, 0.4]))


if __name__ == "__main__":
    main()
