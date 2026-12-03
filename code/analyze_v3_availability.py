"""Controlled gate for free-space evidence availability, with no real labels."""
import argparse
import json

import numpy as np

from autodl_v3_freespace_gate import auc


def conformal_lower_threshold(values, alpha=0.1):
    values = np.sort(np.asarray(values, float))
    if not len(values):
        raise ValueError("availability calibration is empty")
    # At most alpha of exchangeable correct cases should fall strictly below the threshold.
    rank = max(0, int(np.floor(alpha * (len(values) + 1))) - 1)
    return float(values[rank])


def analyze_profile(availability, scores, alpha):
    scene_ids = np.asarray(availability["scene_ids"], int)
    true_availability = np.asarray(availability["true"], float)
    true_surface = np.asarray(scores["true"]["surface"], float)
    true_free = np.asarray(scores["true"]["free"], float)
    calibration = scene_ids % 2 == 0
    test = ~calibration
    threshold = conformal_lower_threshold(true_availability[calibration], alpha)
    true_keep = test & (true_availability >= threshold)
    output = {
        "availability_alpha": alpha,
        "threshold": threshold,
        "true_test_coverage": float(np.mean(true_availability[test] >= threshold)),
        "translation": {},
        "rotation": {},
    }
    for kind in ("translation", "rotation"):
        for dose, wrong_availability_values in availability[kind].items():
            wrong_availability = np.asarray(wrong_availability_values, float)
            wrong_keep = test & (wrong_availability >= threshold)
            # Compare only objects for which both the true and perturbed candidate have evidence.
            paired = true_keep & wrong_keep
            wrong_surface = np.asarray(scores[kind][dose]["surface"], float)
            wrong_free = np.asarray(scores[kind][dose]["free"], float)
            output[kind][dose] = {
                "pair_coverage": float(np.mean(paired[test])),
                "n_pair": int(np.count_nonzero(paired)),
                "surface_auroc": auc(true_surface[paired], wrong_surface[paired]),
                "free_auroc": auc(true_free[paired], wrong_free[paired]),
                "combined_auroc": auc(
                    true_surface[paired] + true_free[paired],
                    wrong_surface[paired] + wrong_free[paired]),
            }
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--output", default="analyze_v3_availability_results.json")
    args = parser.parse_args()
    with open(args.input, encoding="utf-8") as handle:
        data = json.load(handle)
    output = {}
    for profile, availability in data["raw_availability_profiles"].items():
        views, tolerance = profile.split("_tol")
        score_profile = "raw_main" if profile == data["main_profile"] else None
        if score_profile is None:
            # Only the main score arrays were retained; availability for other profiles is descriptive.
            output[profile] = {
                "true_availability_median": float(np.median(availability["true"])),
                "true_availability_p10": float(np.quantile(availability["true"], 0.1)),
            }
        else:
            output[profile] = analyze_profile(availability, data[score_profile], args.alpha)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
