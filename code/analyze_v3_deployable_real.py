"""Session-split evaluation for the pre-registered deployable V3 real-data gate."""
import argparse
from collections import Counter
import json

import numpy as np

from analyze_v3_selfcam_conformal import tail_probability
from autodl_v3_freespace_gate import auc


METRICS = ("centroid", "surface", "free", "combined")


def session_folds(sessions):
    counts = Counter(sessions)
    totals = [0, 0, 0]
    assignment = {}
    for session, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        fold = min(range(3), key=lambda index: (totals[index], index))
        assignment[session] = fold
        totals[fold] += count
    return assignment


def _surprise(calibration_rows, rows, component):
    calibration = [row["scores"][component] for row in calibration_rows]
    values = [row["scores"][component] for row in rows]
    return -np.log(tail_probability(calibration, values))


def cross_calibrate(rows):
    folds = session_folds(row["session"] for row in rows)
    output = []
    fold_diagnostics = []
    for test_fold in range(3):
        map_fold, final_fold = (test_fold + 1) % 3, (test_fold + 2) % 3
        test = [row for row in rows if folds[row["session"]] == test_fold]
        mapping = [row for row in rows
                   if folds[row["session"]] == map_fold and row["reward"] == 1]
        final = [row for row in rows
                 if folds[row["session"]] == final_fold and row["reward"] == 1]
        if len(mapping) < 10 or len(final) < 10:
            raise ValueError(f"fold {test_fold} has insufficient successful calibration cases")

        final_surface = _surprise(mapping, final, "surface")
        final_free = _surprise(mapping, final, "free")
        test_surface = _surprise(mapping, test, "surface")
        test_free = _surprise(mapping, test, "free")
        final_stats = {
            "centroid": np.asarray([row["scores"]["centroid"] for row in final]),
            "surface": final_surface,
            "free": final_free,
            "combined": final_surface + final_free,
        }
        test_stats = {
            "centroid": np.asarray([row["scores"]["centroid"] for row in test]),
            "surface": test_surface,
            "free": test_free,
            "combined": test_surface + test_free,
        }
        evidence = {
            metric: -np.log(tail_probability(final_stats[metric], test_stats[metric]))
            for metric in METRICS
        }
        for index, row in enumerate(test):
            output.append({**row, "fold": test_fold,
                           "evidence": {metric: float(evidence[metric][index])
                                        for metric in METRICS}})
        fold_diagnostics.append({
            "test_fold": test_fold,
            "n_map_success": len(mapping),
            "n_final_success": len(final),
            "n_test": len(test),
            "map_sessions": sorted({row["session"] for row in mapping}),
            "final_sessions": sorted({row["session"] for row in final}),
            "test_sessions": sorted({row["session"] for row in test}),
        })
    return output, fold_diagnostics


def metric_summary(rows):
    labels = np.asarray([row["reward"] == 0 for row in rows], int)
    output = {}
    for metric in METRICS:
        values = np.asarray([row["evidence"][metric] for row in rows], float)
        output[metric] = {
            "auroc": auc(values[labels == 0], values[labels == 1]),
        }
    return output


def cluster_bootstrap(rows, iterations, seed):
    sessions = sorted({row["session"] for row in rows})
    by_session = {session: [row for row in rows if row["session"] == session]
                  for session in sessions}
    rng = np.random.RandomState(seed)
    deltas = []
    for _ in range(iterations):
        sampled = rng.choice(sessions, len(sessions), replace=True)
        sample = [row for session in sampled for row in by_session[session]]
        labels = np.asarray([row["reward"] == 0 for row in sample], int)
        if not np.any(labels == 0) or not np.any(labels == 1):
            continue
        surface = np.asarray([row["evidence"]["surface"] for row in sample])
        combined = np.asarray([row["evidence"]["combined"] for row in sample])
        deltas.append(
            auc(combined[labels == 0], combined[labels == 1]) -
            auc(surface[labels == 0], surface[labels == 1]))
    deltas = np.asarray(deltas)
    return {
        "iterations_valid": int(len(deltas)),
        "median": float(np.median(deltas)),
        "ci95": np.quantile(deltas, [0.025, 0.975]).astype(float).tolist(),
        "probability_nonpositive": float(np.mean(deltas <= 0.0)),
    }


def coverage_summary(rows, abstained):
    all_rows = [{**row, "decided": True} for row in rows] + [
        {**row, "decided": False} for row in abstained]

    def summarize(subset):
        total = len(subset)
        decided = sum(row["decided"] for row in subset)
        return {"n": total, "decided": decided,
                "coverage": decided / total if total else None}

    success = summarize([row for row in all_rows if row["reward"] == 1])
    failure = summarize([row for row in all_rows if row["reward"] == 0])
    return {
        "overall": summarize(all_rows),
        "success": success,
        "failure": failure,
        "absolute_label_gap": abs(success["coverage"] - failure["coverage"]),
        "by_dataset": {
            dataset: summarize([row for row in all_rows if row["dataset"] == dataset])
            for dataset in sorted({row["dataset"] for row in all_rows})
        },
    }


def ranks(values):
    values = np.asarray(values, float)
    order = np.argsort(values, kind="mergesort")
    result = np.empty(len(values), float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        result[order[start:end]] = 0.5 * (start + end - 1)
        start = end
    return result


def spearman(left, right):
    left, right = ranks(left), ranks(right)
    if np.std(left) <= 0.0 or np.std(right) <= 0.0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def quality_audit(rows):
    fields = ["heldout_residual", "det_source", "det_target", "n_source0",
              "n_source1", "camera_reprojection_p95"]
    fields.extend(field for field in (
        "free_testable_fraction", "free_occluded_fraction", "free_violating_fraction",
        "plane_residual", "plane_inlier_fraction")
                  if rows and all(field in row["quality"] for row in rows))
    output = {}
    labels = [row["reward"] == 0 for row in rows]
    for field in fields:
        quality = [row["quality"][field] for row in rows]
        output[field] = {
            "failure_correlation": spearman(quality, labels),
            **{f"{metric}_correlation": spearman(
                quality, [row["evidence"][metric] for row in rows])
               for metric in METRICS},
        }
    return output


def rejection_rates(rows):
    successes = [row for row in rows if row["reward"] == 1]
    return {
        str(alpha): {
            metric: float(np.mean([
                row["evidence"][metric] >= -np.log(alpha) for row in successes]))
            for metric in METRICS
        }
        for alpha in (0.05, 0.1, 0.2)
    }


def analyze(paths, iterations, seed, min_testable_fraction=None):
    raw, abstained = [], []
    protocols = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        raw.extend(data["rows"])
        abstained.extend(data["abstained_rows"])
        protocols.append(data["protocol"])
    if min_testable_fraction is not None and not 0.0 <= min_testable_fraction <= 1.0:
        raise ValueError("min_testable_fraction must be in [0, 1]")
    base_coverage = coverage_summary(raw, abstained)
    if min_testable_fraction is not None:
        unsupported = [row for row in raw
                       if row["quality"]["free_testable_fraction"] < min_testable_fraction]
        raw = [row for row in raw
               if row["quality"]["free_testable_fraction"] >= min_testable_fraction]
        abstained = abstained + [
            {"dataset": row["dataset"], "session": row["session"], "task": row["task"],
             "reward": row["reward"], "reason": "insufficient_free_evidence"}
            for row in unsupported
        ]
    scored, folds = cross_calibrate(raw)
    pooled = metric_summary(scored)
    per_dataset = {
        dataset: metric_summary([row for row in scored if row["dataset"] == dataset])
        for dataset in sorted({row["dataset"] for row in scored})
    }
    per_task = {
        task: metric_summary([row for row in scored if row["task"] == task])
        for task in sorted({row["task"] for row in scored})
    }
    bootstrap = cluster_bootstrap(scored, iterations, seed)
    coverage = coverage_summary(raw, abstained)
    robot_nonnegative = all(
        values["combined"]["auroc"] >= values["surface"]["auroc"]
        for values in per_dataset.values())
    go = (bootstrap["median"] > 0.0 and bootstrap["ci95"][0] > 0.0 and
          robot_nonnegative and coverage["success"]["coverage"] >= 0.5 and
          coverage["failure"]["coverage"] >= 0.5 and
          coverage["absolute_label_gap"] <= 0.15)
    return {
        "protocols": protocols,
        "split": "three_way_rotating_session_split",
        "minimum_testable_fraction": min_testable_fraction,
        "n_scored": len(scored),
        "folds": folds,
        "coverage": coverage,
        "base_geometry_coverage": base_coverage,
        "true_rejection_rate": rejection_rates(scored),
        "pooled": pooled,
        "per_dataset": per_dataset,
        "per_task": per_task,
        "combined_minus_surface_session_bootstrap": bootstrap,
        "quality_audit": quality_audit(scored),
        "decision": "go" if go else "mechanism_only_or_stop",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260718)
    parser.add_argument("--min-testable-fraction", type=float)
    parser.add_argument("--output", default="analyze_v3_deployable_real_results.json")
    args = parser.parse_args()
    result = analyze(args.inputs, args.iterations, args.seed, args.min_testable_fraction)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print("coverage", result["coverage"])
    print("true rejection", result["true_rejection_rate"])
    print("pooled", result["pooled"])
    print("bootstrap", result["combined_minus_surface_session_bootstrap"])
    print("decision", result["decision"])


if __name__ == "__main__":
    main()
