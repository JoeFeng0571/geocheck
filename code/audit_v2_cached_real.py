"""Task-disjoint audit of the V2 certificate on cached real-robot decompositions.

This script consumes the per-episode output of ``real_decompose_remote.py``.  It does not call the
backbone again and does not use failure labels to fit thresholds.  For each held-out object task, the
null is fitted only on successful episodes from the other tasks.  This is labeled-success calibration,
not a label-free guarantee; the leave-one-task-out split tests transfer to unseen object pairs.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from geocheck import (
    CertificateConfig,
    CertificateResult,
    fit_certificate_calibration,
)


def task_key(row):
    return " | ".join((str(row["x"]), str(row["y"]), str(row["kind"])))


def auc(labels, scores):
    """Tie-aware Mann-Whitney AUROC, with failure as the positive class."""
    labels = np.asarray(labels, int)
    scores = np.asarray(scores, float)
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    if not len(positive) or not len(negative):
        return float("nan")
    comparisons = positive[:, None] - negative[None, :]
    return float((np.count_nonzero(comparisons > 0) +
                  0.5 * np.count_nonzero(comparisons == 0)) /
                 comparisons.size)


def wilson(successes, total, z=1.959963984540054):
    if total == 0:
        return [None, None]
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    radius = z * np.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denominator
    return [float(center - radius), float(center + radius)]


def rate_summary(labels, scores):
    labels = np.asarray(labels, int)
    scores = np.asarray(scores, float)
    predicted_failure = scores > 1.0
    success_mask = labels == 0
    failure_mask = labels == 1
    false_rejections = int(np.count_nonzero(predicted_failure & success_mask))
    detections = int(np.count_nonzero(predicted_failure & failure_mask))
    n_success = int(np.count_nonzero(success_mask))
    n_failure = int(np.count_nonzero(failure_mask))
    return {
        "fpr": false_rejections / n_success if n_success else None,
        "fpr_wilson95": wilson(false_rejections, n_success),
        "tpr": detections / n_failure if n_failure else None,
        "tpr_wilson95": wilson(detections, n_failure),
        "n_success": n_success,
        "n_failure": n_failure,
    }


def component_values(row, scale_mode):
    scale = 1.0
    if scale_mode == "radius":
        scale = float(row["r_obj"])
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("r_obj must be finite and positive for radius scaling")
    elif scale_mode != "metric":
        raise ValueError("scale_mode must be 'metric' or 'radius'")
    return float(row["d_cent"]) / scale, float(row["d_shape"]) / scale


def calibration_result(row, config, scale_mode):
    translation, geometry = component_values(row, scale_mode)
    return CertificateResult(
        raw={"translation": translation, "geometry": geometry},
        diagnostics={"config_signature": config.signature(),
                     "studentized": scale_mode != "metric"},
    )


def finite_and_weld_valid(row, weld_gate):
    values = (row.get("d_cent"), row.get("d_shape"), row.get("weld_resid"), row.get("r_obj"))
    if any(value is None or not np.isfinite(float(value)) for value in values):
        return False
    return float(row["weld_resid"]) <= weld_gate and int(row.get("n_good", 0)) >= 30


def json_threshold(value):
    value = float(value)
    return value if np.isfinite(value) else None


def cluster_bootstrap(records, methods, repeats, seed):
    rng = np.random.RandomState(seed)
    tasks = sorted({row["task"] for row in records})
    by_task = {task: [row for row in records if row["task"] == task] for task in tasks}
    draws = {method: [] for method in methods}
    draws["combined_minus_centroid"] = []
    for _ in range(repeats):
        sampled = rng.choice(tasks, size=len(tasks), replace=True)
        rows = [row for task in sampled for row in by_task[task]]
        labels = [row["label"] for row in rows]
        values = {method: auc(labels, [row[method] for row in rows]) for method in methods}
        if all(np.isfinite(value) for value in values.values()):
            for method, value in values.items():
                draws[method].append(value)
            draws["combined_minus_centroid"].append(values["combined"] - values["centroid"])
    output = {}
    for name, values in draws.items():
        values = np.asarray(values, float)
        output[name] = {
            "median": float(np.median(values)),
            "ci95": np.quantile(values, [0.025, 0.975]).astype(float).tolist(),
            "n_valid": int(len(values)),
        }
    output["combined_minus_centroid"]["probability_le_zero"] = float(
        np.mean(np.asarray(draws["combined_minus_centroid"]) <= 0.0))
    return output


def run_audit(data, alpha=0.05, weld_gate=0.02, bootstrap_repeats=5000, seed=20260718,
              scale_mode="metric", combined_correction="bonferroni"):
    episodes = list(data["per_episode"])
    for row in episodes:
        row["task"] = task_key(row)
    tasks = sorted({row["task"] for row in episodes})
    config = CertificateConfig(require_weld_quality=True, min_points=30)
    scored = []
    folds = []

    for held_task in tasks:
        train = [row for row in episodes
                 if row["task"] != held_task and int(row["reward"]) == 1 and
                 finite_and_weld_valid(row, weld_gate)]
        test = [row for row in episodes
                if row["task"] == held_task and finite_and_weld_valid(row, weld_gate)]
        # The joint correction splits the calibration cases in half.  Shuffle first so the cache's
        # task-contiguous ordering cannot decide which object pairs set scales and which set the tail.
        fold_seed = seed + sum((index + 1) * ord(char) for index, char in enumerate(held_task))
        permutation = np.random.RandomState(fold_seed).permutation(len(train))
        train = [train[index] for index in permutation]
        nulls = [calibration_result(row, config, scale_mode) for row in train]
        combined_cal = fit_certificate_calibration(
            nulls, alpha=alpha, components=("translation", "geometry"),
            correction=combined_correction, provenance="labeled_success_other_tasks")
        centroid_cal = fit_certificate_calibration(
            nulls, alpha=alpha, components=("translation",), correction="none",
            provenance="labeled_success_other_tasks")
        shape_cal = fit_certificate_calibration(
            nulls, alpha=alpha, components=("geometry",), correction="none",
            provenance="labeled_success_other_tasks")
        train_groups = [row["task"] for row in train]
        grouped_centroid_cal = fit_certificate_calibration(
            nulls, alpha=alpha, components=("translation",), correction="none",
            provenance="labeled_success_other_tasks_grouped", groups=train_groups)
        grouped_combined_cal = fit_certificate_calibration(
            nulls, alpha=alpha, components=("translation", "geometry"),
            correction="bonferroni", provenance="labeled_success_other_tasks_grouped",
            groups=train_groups)
        if not (combined_cal.valid and centroid_cal.valid and shape_cal.valid):
            raise RuntimeError(f"invalid calibration in fold {held_task}")

        for row in test:
            d_cent, d_shape = component_values(row, scale_mode)
            scored.append({
                "task": held_task,
                "label": int(int(row["reward"]) == 0),
                "centroid": d_cent / centroid_cal.thresholds["translation"],
                "shape": d_shape / shape_cal.thresholds["geometry"],
                "combined": max(
                    d_cent / combined_cal.thresholds["translation"],
                    d_shape / combined_cal.thresholds["geometry"],
                ),
            })
        folds.append({
            "held_task": held_task,
            "n_calibration_success": len(train),
            "n_test_decided": len(test),
            "n_test_abstained": sum(
                not finite_and_weld_valid(row, weld_gate)
                for row in episodes if row["task"] == held_task),
            "thresholds_combined": combined_cal.thresholds,
            "threshold_centroid": centroid_cal.thresholds["translation"],
            "threshold_shape": shape_cal.thresholds["geometry"],
            "grouped_centroid_calibration": {
                "valid": grouped_centroid_cal.valid,
                "reasons": grouped_centroid_cal.reasons,
                "n_groups": grouped_centroid_cal.n_groups,
                "threshold": json_threshold(grouped_centroid_cal.thresholds["translation"]),
            },
            "grouped_combined_calibration": {
                "valid": grouped_combined_cal.valid,
                "reasons": grouped_combined_cal.reasons,
                "n_groups": grouped_combined_cal.n_groups,
                "thresholds": {
                    key: json_threshold(value)
                    for key, value in grouped_combined_cal.thresholds.items()
                },
            },
        })

    labels = [row["label"] for row in scored]
    methods = ("centroid", "shape", "combined")
    metrics = {}
    for method in methods:
        method_scores = [row[method] for row in scored]
        metrics[method] = {
            "auroc": auc(labels, method_scores),
            **rate_summary(labels, method_scores),
        }

    per_task = []
    for task in tasks:
        rows = [row for row in scored if row["task"] == task]
        task_labels = [row["label"] for row in rows]
        per_task.append({
            "task": task,
            "n_decided": len(rows),
            **{method: {
                "auroc": auc(task_labels, [row[method] for row in rows]),
                **rate_summary(task_labels, [row[method] for row in rows]),
            } for method in methods},
        })

    n_total = len(episodes)
    n_decided = len(scored)
    n_failure_total = sum(int(row["reward"]) == 0 for row in episodes)
    n_success_total = n_total - n_failure_total
    n_failure_decided = sum(row["label"] for row in scored)
    n_success_decided = n_decided - n_failure_decided
    return {
        "protocol": {
            "split": "leave_one_object_task_out",
            "calibration": "successful episodes from the other tasks only",
            "provenance": "labeled_success_other_tasks",
            "guarantee": "conditional on cross-task exchangeability; not label-free",
            "alpha": alpha,
            "scale_mode": scale_mode,
            "combined_correction": combined_correction,
            "weld_gate": weld_gate,
            "min_n_good": 30,
            "bootstrap": f"task-cluster bootstrap, {bootstrap_repeats} repeats",
        },
        "coverage": {
            "overall": n_decided / n_total,
            "success": n_success_decided / n_success_total,
            "failure": n_failure_decided / n_failure_total,
            "n_total": n_total,
            "n_decided": n_decided,
            "n_abstained": n_total - n_decided,
        },
        "metrics": metrics,
        "cross_task_guarantee": {
            "unit": "object task",
            "valid_centroid_folds": sum(
                fold["grouped_centroid_calibration"]["valid"] for fold in folds),
            "valid_combined_folds": sum(
                fold["grouped_combined_calibration"]["valid"] for fold in folds),
            "n_folds": len(folds),
            "interpretation": (
                "episode-level metrics are exploratory when grouped calibration is invalid"),
        },
        "task_cluster_bootstrap": cluster_bootstrap(
            scored, methods, bootstrap_repeats, seed),
        "folds": folds,
        "per_task": per_task,
    }


def print_summary(result):
    coverage = result["coverage"]
    print("Task-disjoint cached real-data audit")
    print(f"coverage: {coverage['overall']:.3f} "
          f"({coverage['n_decided']}/{coverage['n_total']}; "
          f"{coverage['n_abstained']} abstained)")
    for name, values in result["metrics"].items():
        bootstrap = result["task_cluster_bootstrap"][name]
        print(f"{name:>8}: AUROC {values['auroc']:.3f} "
              f"cluster95 [{bootstrap['ci95'][0]:.3f}, {bootstrap['ci95'][1]:.3f}] | "
              f"FPR {values['fpr']:.3f} | TPR {values['tpr']:.3f}")
    difference = result["task_cluster_bootstrap"]["combined_minus_centroid"]
    print(f"combined - centroid AUROC: median {difference['median']:+.3f}, "
          f"cluster95 [{difference['ci95'][0]:+.3f}, {difference['ci95'][1]:+.3f}], "
          f"P(diff<=0)={difference['probability_le_zero']:.3f}")
    guarantee = result["cross_task_guarantee"]
    print(f"finite group-level calibration: centroid "
          f"{guarantee['valid_centroid_folds']}/{guarantee['n_folds']} folds, combined "
          f"{guarantee['valid_combined_folds']}/{guarantee['n_folds']} folds")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path,
                        default=Path("audit_v2_cached_real_results.json"))
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--weld-gate", type=float, default=0.02)
    parser.add_argument("--scale-mode", choices=("metric", "radius"), default="metric")
    parser.add_argument("--combined-correction", choices=("bonferroni", "joint"),
                        default="bonferroni")
    parser.add_argument("--bootstrap-repeats", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260718)
    args = parser.parse_args()
    with args.input.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    result = run_audit(
        data, alpha=args.alpha, weld_gate=args.weld_gate,
        bootstrap_repeats=args.bootstrap_repeats, seed=args.seed,
        scale_mode=args.scale_mode, combined_correction=args.combined_correction)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print_summary(result)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
