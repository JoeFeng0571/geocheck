"""Describe what the cached real-execution components can and cannot detect.

All thresholded quantities in this file are explicitly diagnostics.  They are not deployment claims:
the task-grouped audit determines whether a transferable conformal threshold is available.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def auc(labels, scores):
    labels = np.asarray(labels, int)
    scores = np.asarray(scores, float)
    positive, negative = scores[labels == 1], scores[labels == 0]
    differences = positive[:, None] - negative[None, :]
    return float((np.count_nonzero(differences > 0) +
                  0.5 * np.count_nonzero(differences == 0)) / differences.size)


def average_ranks(values):
    values = np.asarray(values, float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1)
        start = end
    return ranks


def spearman(left, right):
    left, right = average_ranks(left), average_ranks(right)
    if np.std(left) == 0.0 or np.std(right) == 0.0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def distribution(values):
    values = np.asarray(values, float)
    return {
        "n": len(values),
        "median": float(np.median(values)),
        "q25": float(np.quantile(values, 0.25)),
        "q75": float(np.quantile(values, 0.75)),
        "q95": float(np.quantile(values, 0.95)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("decomposition", type=Path)
    parser.add_argument("--task-audit", type=Path, required=True)
    parser.add_argument("--hierarchical-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("analyze_v2_evidence_results.json"))
    parser.add_argument("--weld-gate", type=float, default=0.02)
    args = parser.parse_args()

    data = json.loads(args.decomposition.read_text(encoding="utf-8"))
    task_audit = json.loads(args.task_audit.read_text(encoding="utf-8"))
    hierarchical = json.loads(args.hierarchical_audit.read_text(encoding="utf-8"))
    rows = [row for row in data["per_episode"]
            if float(row["weld_resid"]) <= args.weld_gate and int(row["n_good"]) >= 30]
    for row in rows:
        row["shape_excess"] = max(float(row["d_shape"]) - float(row["rigid_resid"]), 0.0)
        row["shape_excess_over_r"] = row["shape_excess"] / float(row["r_obj"])
        row["shape_glr_ratio"] = float(row["d_shape"]) / max(float(row["rigid_resid"]), 1e-9)
    labels = np.asarray([int(row["reward"] == 0) for row in rows], int)
    success = labels == 0
    failure = labels == 1
    fields = ("d_cent", "d_shape", "shape_excess", "shape_excess_over_r", "shape_glr_ratio",
              "d_cent_over_r", "frac_invariant",
              "theta_equiv_deg", "weld_resid", "rigid_resid", "rot_angle", "deform_frac")
    values = {field: np.asarray([row[field] for row in rows], float) for field in fields}

    component_summary = {}
    for field in fields:
        component_summary[field] = {
            "success": distribution(values[field][success]),
            "failure": distribution(values[field][failure]),
            "failure_auroc": auc(labels, values[field]),
        }

    # This pooled 95th-percentile diagnostic asks whether shape catches failures centroid misses.  It
    # intentionally does not masquerade as a valid cross-task threshold.
    cent_threshold = float(np.quantile(values["d_cent"][success], 0.95, method="higher"))
    shape_threshold = float(np.quantile(values["d_shape"][success], 0.95, method="higher"))
    cent_flag = values["d_cent"] > cent_threshold
    shape_flag = values["d_shape"] > shape_threshold
    unique_detection = {
        "warning": "pooled-success diagnostic only; task labels are not exchangeable",
        "centroid_success_q95": cent_threshold,
        "shape_success_q95": shape_threshold,
        "n_failures": int(failure.sum()),
        "centroid_only": int(np.count_nonzero(failure & cent_flag & ~shape_flag)),
        "shape_only": int(np.count_nonzero(failure & shape_flag & ~cent_flag)),
        "both": int(np.count_nonzero(failure & shape_flag & cent_flag)),
        "neither": int(np.count_nonzero(failure & ~shape_flag & ~cent_flag)),
    }

    invariant_failure = {}
    for threshold in (0.25, 0.5, 0.75):
        mask = failure & (values["frac_invariant"] >= threshold)
        invariant_failure[str(threshold)] = {
            "n": int(mask.sum()),
            "fraction_of_failures": float(mask.sum() / failure.sum()),
            "centroid_flagged": int(np.count_nonzero(mask & cent_flag)),
            "shape_flagged": int(np.count_nonzero(mask & shape_flag)),
        }

    task_rows = []
    tasks = sorted({(row["x"], row["y"], row["kind"]) for row in rows})
    for task in tasks:
        mask = np.asarray([(row["x"], row["y"], row["kind"]) == task for row in rows])
        task_labels = labels[mask]
        task_rows.append({
            "task": " | ".join(task),
            "n": int(mask.sum()),
            "n_failure": int(task_labels.sum()),
            "centroid_auroc": auc(task_labels, values["d_cent"][mask]),
            "shape_auroc": auc(task_labels, values["d_shape"][mask]),
            "success_centroid_median": float(np.median(values["d_cent"][mask & success])),
            "success_shape_median": float(np.median(values["d_shape"][mask & success])),
            "failure_centroid_only": int(np.count_nonzero(
                mask & failure & cent_flag & ~shape_flag)),
            "failure_shape_only": int(np.count_nonzero(
                mask & failure & shape_flag & ~cent_flag)),
            "failure_both": int(np.count_nonzero(mask & failure & shape_flag & cent_flag)),
            "failure_neither": int(np.count_nonzero(
                mask & failure & ~shape_flag & ~cent_flag)),
            "failure_invariant_ge_0_5": int(np.count_nonzero(
                mask & failure & (values["frac_invariant"] >= 0.5))),
        })

    result = {
        "scope": {
            "dataset": data["summary"].get("name"),
            "backbone": data["summary"].get("backbone"),
            "n_input": len(data["per_episode"]),
            "n_after_weld_gate": len(rows),
            "weld_gate": args.weld_gate,
        },
        "components": component_summary,
        "correlations": {
            "d_cent_vs_d_shape": spearman(values["d_cent"], values["d_shape"]),
            "d_shape_vs_weld_resid": spearman(values["d_shape"], values["weld_resid"]),
            "d_cent_vs_weld_resid": spearman(values["d_cent"], values["weld_resid"]),
            "d_shape_vs_object_radius": spearman(
                values["d_shape"], np.asarray([row["r_obj"] for row in rows], float)),
            "shape_excess_vs_object_radius": spearman(
                values["shape_excess"], np.asarray([row["r_obj"] for row in rows], float)),
            "shape_excess_vs_weld_resid": spearman(
                values["shape_excess"], values["weld_resid"]),
        },
        "pooled_unique_detection": unique_detection,
        "invariant_failure_diagnostic": invariant_failure,
        "per_task": task_rows,
        "task_disjoint_audit": {
            "metrics": task_audit["metrics"],
            "cross_task_guarantee": task_audit["cross_task_guarantee"],
        },
        "rotation_contract": hierarchical["pose_contract_real_images"],
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")

    print(f"real execution: {len(rows)}/{len(data['per_episode'])} pass weld gate")
    for field in ("d_cent", "d_shape", "shape_excess", "shape_excess_over_r",
                  "shape_glr_ratio", "d_cent_over_r", "frac_invariant"):
        summary = component_summary[field]
        print(f"{field:>16}: AUROC {summary['failure_auroc']:.3f}, "
              f"success med {summary['success']['median']:.4f}, "
              f"failure med {summary['failure']['median']:.4f}")
    print("pooled 95% diagnostic failures: "
          f"centroid-only={unique_detection['centroid_only']}, "
          f"shape-only={unique_detection['shape_only']}, both={unique_detection['both']}, "
          f"neither={unique_detection['neither']}")
    print(f"Spearman shape-weld={result['correlations']['d_shape_vs_weld_resid']:.3f}, "
          f"centroid-shape={result['correlations']['d_cent_vs_d_shape']:.3f}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
