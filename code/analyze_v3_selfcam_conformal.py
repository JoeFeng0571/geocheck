"""Three-way scene-split calibration for heterogeneous V3 evidence.

For each held-out scene fold, one disjoint scene fold maps surface and free-space
scores to upper-tail probabilities, and the other calibrates the final statistic.
Only correct executions are used by either calibration stage.
"""
import argparse
import json

import numpy as np

from autodl_v3_freespace_gate import auc, paired_win


def tail_probability(calibration, values):
    calibration = np.sort(np.asarray(calibration, float))
    values = np.asarray(values, float)
    count_ge = len(calibration) - np.searchsorted(calibration, values, side="left")
    return (count_ge + 1.0) / (len(calibration) + 1.0)


def marginal_surprise(surface_cal, free_cal, surface, free):
    p_surface = tail_probability(surface_cal, surface)
    p_free = tail_probability(free_cal, free)
    return -np.log(p_surface), -np.log(p_free)


def extract(raw, kind, dose=None):
    node = raw["true"] if kind == "true" else raw[kind][str(dose)]
    return np.asarray(node["surface"], float), np.asarray(node["free"], float)


def calibrated_evidence(raw, kind, dose=None):
    scene_ids = np.asarray(raw["scene_ids"], int)
    surface, free = extract(raw, kind, dose)
    true_surface, true_free = extract(raw, "true")
    output = {metric: np.empty(len(scene_ids), float)
              for metric in ("surface", "free", "combined")}
    for test_fold in range(3):
        map_fold, final_fold = (test_fold + 1) % 3, (test_fold + 2) % 3
        test = scene_ids % 3 == test_fold
        map_cal = scene_ids % 3 == map_fold
        final_cal = scene_ids % 3 == final_fold

        test_surface, test_free = marginal_surprise(
            true_surface[map_cal], true_free[map_cal], surface[test], free[test])
        cal_surface, cal_free = marginal_surprise(
            true_surface[map_cal], true_free[map_cal],
            true_surface[final_cal], true_free[final_cal])

        test_stats = {
            "surface": test_surface,
            "free": test_free,
            "combined": test_surface + test_free,
        }
        cal_stats = {
            "surface": cal_surface,
            "free": cal_free,
            "combined": cal_surface + cal_free,
        }
        for metric in output:
            output[metric][test] = -np.log(
                tail_probability(cal_stats[metric], test_stats[metric]))
    return output


def clustered_bootstrap(scene_ids, true, wrong, iterations, seed):
    scene_ids = np.asarray(scene_ids, int)
    scenes = np.unique(scene_ids)
    rng = np.random.RandomState(seed)
    deltas = []
    for _ in range(iterations):
        sampled = rng.choice(scenes, len(scenes), replace=True)
        index = np.concatenate([np.where(scene_ids == scene)[0] for scene in sampled])
        deltas.append(
            auc(true["combined"][index], wrong["combined"][index]) -
            auc(true["surface"][index], wrong["surface"][index]))
    deltas = np.asarray(deltas)
    return {
        "delta_median": float(np.median(deltas)),
        "ci95": [float(np.quantile(deltas, 0.025)),
                 float(np.quantile(deltas, 0.975))],
        "probability_nonpositive": float(np.mean(deltas <= 0.0)),
    }


def analyze(path, iterations, seed):
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)["raw_main"]
    scene_ids = np.asarray(raw["scene_ids"], int)
    true = calibrated_evidence(raw, "true")
    output = {
        "input": path,
        "n_scene": int(len(np.unique(scene_ids))),
        "n_mover": int(len(scene_ids)),
        "calibration": "three_way_scene_split",
        "true_rejection_rate": {},
        "translation": {},
        "rotation": {},
    }
    for alpha in (0.05, 0.1, 0.2):
        cutoff = -np.log(alpha)
        output["true_rejection_rate"][str(alpha)] = {
            metric: float(np.mean(values >= cutoff)) for metric, values in true.items()
        }
    doses = {
        "translation": (0.005, 0.01, 0.02, 0.04, 0.08),
        "rotation": (2.0, 5.0, 10.0, 15.0, 30.0),
    }
    for kind, values in doses.items():
        for dose in values:
            wrong = calibrated_evidence(raw, kind, dose)
            row = {
                metric: {
                    "auroc": auc(true[metric], wrong[metric]),
                    "paired_win": paired_win(true[metric], wrong[metric]),
                }
                for metric in true
            }
            row["combined_minus_surface_bootstrap"] = clustered_bootstrap(
                scene_ids, true, wrong, iterations, seed + int(1000 * dose))
            output[kind][str(dose)] = row
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="v3_freespace_pi3_selfcam_60.json")
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260718)
    parser.add_argument("--output", default="analyze_v3_selfcam_conformal_results.json")
    args = parser.parse_args()
    result = analyze(args.input, args.iterations, args.seed)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print("true rejection", result["true_rejection_rate"])
    for kind in ("translation", "rotation"):
        print(kind)
        for dose, row in result[kind].items():
            bootstrap = row["combined_minus_surface_bootstrap"]
            print(f"  {dose}: {row['surface']['auroc']:.3f} -> "
                  f"{row['combined']['auroc']:.3f}, delta "
                  f"{bootstrap['delta_median']:.3f} {bootstrap['ci95']}")


if __name__ == "__main__":
    main()
