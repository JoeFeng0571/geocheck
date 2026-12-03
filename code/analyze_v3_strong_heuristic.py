"""Pre-registered dense V3 versus strong task-specific support heuristic."""
import argparse
import json

import numpy as np

from analyze_v3_deployable_real import coverage_summary, session_folds
from analyze_v3_selfcam_conformal import tail_probability
from autodl_v3_freespace_gate import auc


METHODS = ("centroid", "surface", "strong_heuristic", "dense_joint")


def average_precision(negative, positive):
    negative, positive = np.asarray(negative, float), np.asarray(positive, float)
    scores = np.concatenate([negative, positive])
    labels = np.concatenate([np.zeros(len(negative), int), np.ones(len(positive), int)])
    if not len(positive):
        return float("nan")
    thresholds = np.unique(scores)[::-1]
    previous_recall = 0.0
    result = 0.0
    for threshold in thresholds:
        predicted = scores >= threshold
        true_positive = int(np.count_nonzero(predicted & (labels == 1)))
        false_positive = int(np.count_nonzero(predicted & (labels == 0)))
        recall = true_positive / len(positive)
        precision = true_positive / max(true_positive + false_positive, 1)
        result += (recall - previous_recall) * precision
        previous_recall = recall
    return float(result)


def surprise(calibration, rows, getter):
    null = [getter(row) for row in calibration]
    values = [getter(row) for row in rows]
    return -np.log(tail_probability(null, values))


def cross_calibrate(rows):
    folds = session_folds(row["session"] for row in rows)
    output, diagnostics = [], []
    getters = {
        "surface": lambda row: row["scores"]["surface"],
        "free": lambda row: row["scores"]["free"],
        "contact": lambda row: row["relation"]["contact_gap"],
        "overhang": lambda row: row["relation"]["overhang"],
    }
    for test_fold in range(3):
        map_fold, final_fold = (test_fold + 1) % 3, (test_fold + 2) % 3
        test = [row for row in rows if folds[row["session"]] == test_fold]
        mapping = [row for row in rows
                   if folds[row["session"]] == map_fold and row["reward"] == 1]
        final = [row for row in rows
                 if folds[row["session"]] == final_fold and row["reward"] == 1]
        if len(mapping) < 10 or len(final) < 10:
            raise ValueError(f"fold {test_fold} has insufficient successful calibration")
        mapped_final = {name: surprise(mapping, final, getter)
                        for name, getter in getters.items()}
        mapped_test = {name: surprise(mapping, test, getter)
                       for name, getter in getters.items()}
        final_stats = {
            "centroid": np.asarray([row["scores"]["centroid"] for row in final]),
            "surface": mapped_final["surface"],
            "strong_heuristic": mapped_final["contact"] + mapped_final["overhang"],
            "dense_joint": mapped_final["surface"] + mapped_final["free"],
        }
        test_stats = {
            "centroid": np.asarray([row["scores"]["centroid"] for row in test]),
            "surface": mapped_test["surface"],
            "strong_heuristic": mapped_test["contact"] + mapped_test["overhang"],
            "dense_joint": mapped_test["surface"] + mapped_test["free"],
        }
        evidence = {
            method: -np.log(tail_probability(final_stats[method], test_stats[method]))
            for method in METHODS
        }
        detector_cut = float(np.quantile(
            [row["quality"]["det_source"] for row in mapping], 0.25))
        weld_cut = float(np.quantile(
            [row["quality"]["heldout_residual"] for row in mapping], 0.75))
        for index, row in enumerate(test):
            degraded = (row["quality"]["det_source"] < detector_cut or
                        row["quality"]["heldout_residual"] > weld_cut)
            output.append({**row, "fold": test_fold, "degraded": bool(degraded),
                           "evidence": {method: float(evidence[method][index])
                                        for method in METHODS}})
        diagnostics.append({
            "test_fold": test_fold,
            "n_mapping_success": len(mapping),
            "n_final_success": len(final),
            "n_test": len(test),
            "detector_q25": detector_cut,
            "weld_q75": weld_cut,
            "test_sessions": sorted({row["session"] for row in test}),
        })
    return output, diagnostics


def metrics(rows):
    labels = np.asarray([row["reward"] == 0 for row in rows], int)
    output = {}
    for method in METHODS:
        values = np.asarray([row["evidence"][method] for row in rows], float)
        output[method] = {
            "auroc": auc(values[labels == 0], values[labels == 1]),
            "auprc": average_precision(values[labels == 0], values[labels == 1]),
            "n_success": int(np.count_nonzero(labels == 0)),
            "n_failure": int(np.count_nonzero(labels == 1)),
        }
    return output


def cluster_bootstrap(rows, iterations, seed):
    sessions = sorted({row["session"] for row in rows})
    by_session = {session: [row for row in rows if row["session"] == session]
                  for session in sessions}
    rng = np.random.RandomState(seed)
    dense_minus_heuristic, surface_minus_heuristic = [], []
    for _ in range(iterations):
        sample = [row for session in rng.choice(sessions, len(sessions), replace=True)
                  for row in by_session[session]]
        labels = np.asarray([row["reward"] == 0 for row in sample], int)
        if not np.any(labels == 0) or not np.any(labels == 1):
            continue
        values = {method: np.asarray([row["evidence"][method] for row in sample])
                  for method in METHODS}
        scores = {method: auc(value[labels == 0], value[labels == 1])
                  for method, value in values.items()}
        dense_minus_heuristic.append(scores["dense_joint"] - scores["strong_heuristic"])
        surface_minus_heuristic.append(scores["surface"] - scores["strong_heuristic"])

    def summarize(values):
        values = np.asarray(values, float)
        return {
            "median": float(np.median(values)),
            "ci95": np.quantile(values, [0.025, 0.975]).astype(float).tolist(),
            "probability_nonpositive": float(np.mean(values <= 0.0)),
            "n_valid": int(len(values)),
        }

    return {
        "dense_minus_strong_heuristic": summarize(dense_minus_heuristic),
        "surface_minus_strong_heuristic": summarize(surface_minus_heuristic),
    }


def rejection_rates(rows):
    successes = [row for row in rows if row["reward"] == 1]
    return {
        str(alpha): {method: float(np.mean([
            row["evidence"][method] >= -np.log(alpha) for row in successes]))
                     for method in METHODS}
        for alpha in (0.05, 0.1, 0.2)
    }


def analyze(paths, threshold, iterations, seed):
    raw, abstained, protocols = [], [], []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        raw.extend(data["rows"])
        abstained.extend(data["abstained_rows"])
        protocols.append(data["protocol"])
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("testable threshold must be in [0, 1]")
    base_coverage = coverage_summary(raw, abstained)
    unsupported = [row for row in raw
                   if row["quality"]["free_testable_fraction"] < threshold]
    supported = [row for row in raw
                 if row["quality"]["free_testable_fraction"] >= threshold]
    all_abstained = abstained + [
        {"dataset": row["dataset"], "session": row["session"], "task": row["task"],
         "reward": row["reward"], "reason": "insufficient_free_evidence"}
        for row in unsupported
    ]
    coverage = coverage_summary(supported, all_abstained)
    scored, folds = cross_calibrate(supported)
    pooled = metrics(scored)
    per_dataset = {dataset: metrics([row for row in scored if row["dataset"] == dataset])
                   for dataset in sorted({row["dataset"] for row in scored})}
    per_task = {task: metrics([row for row in scored if row["task"] == task])
                for task in sorted({row["task"] for row in scored})}
    strata = {name: metrics([row for row in scored if row["degraded"] == flag])
              for name, flag in (("clean", False), ("degraded", True))}
    bootstrap = cluster_bootstrap(scored, iterations, seed)
    difference = bootstrap["dense_minus_strong_heuristic"]
    robots_nonnegative = all(
        value["dense_joint"]["auroc"] >= value["strong_heuristic"]["auroc"]
        for value in per_dataset.values())
    strong_go = (
        difference["ci95"][0] > 0.0 and robots_nonnegative and
        coverage["success"]["coverage"] >= 0.5 and
        coverage["failure"]["coverage"] >= 0.5 and
        coverage["absolute_label_gap"] <= 0.15)
    return {
        "protocols": protocols,
        "preregistration": "PREREG_V3_STRONG_HEURISTIC_KILL.md",
        "testable_threshold": threshold,
        "base_geometry_coverage": base_coverage,
        "supported_coverage": coverage,
        "n_scored": len(scored),
        "folds": folds,
        "true_rejection_rate": rejection_rates(scored),
        "pooled": pooled,
        "per_dataset": per_dataset,
        "per_task": per_task,
        "quality_strata": strata,
        "session_bootstrap": bootstrap,
        "decision": "strong_go" if strong_go else "framework_only_or_stop",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--testable-threshold", type=float, default=0.55)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--output", default="analyze_v3_strong_heuristic_results.json")
    args = parser.parse_args()
    result = analyze(
        args.inputs, args.testable_threshold, args.iterations, args.seed)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print("coverage", result["supported_coverage"])
    print("pooled", result["pooled"])
    print("bootstrap", result["session_bootstrap"])
    print("decision", result["decision"])


if __name__ == "__main__":
    main()
