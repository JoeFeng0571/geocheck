"""Independent preregistered analysis for the fresh Route-B factorial run."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


BOOTSTRAP_SEED = 20260721
BOOTSTRAP_REPEATS = 2000
CLASSES = ("IDENTIFIABILITY_FAIL", "ABSTAIN_GAUGE", "ABSTAIN_OBSERVATION",
           "SIMPLE_SUFFICIENT", "DENSE_POTENTIAL", "BELOW_RESOLUTION")


def source_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_payload(payload):
    if payload.get("schema") != "route_b_fresh_factorial_v2":
        raise ValueError("unexpected factorial schema")
    if payload.get("seed_root") != 20260720 or payload.get("calibration_seed_root") != 20260719:
        raise ValueError("unexpected frozen seeds")
    if payload.get("scenes_per_cell", 0) < 200 or len(payload.get("cells", ())) != 32:
        raise ValueError("confirmatory payload must contain 32 cells with >=200 scenes each")
    root = Path(__file__).resolve().parents[1]
    expected_hashes = {
        "predictor_source_sha256": source_hash(Path(__file__).with_name("boundary_predictor.py")),
        "protocol_sha256": source_hash(root / "ROUTE_B_PREDICTIVE_BOUNDARY_PREREG_20260719.md"),
        "amendment_sha256": source_hash(root / "ROUTE_B_PROTOCOL_AMENDMENT_1_20260719.md"),
        "runner_source_sha256": source_hash(Path(__file__).with_name("run_route_b_factorial.py")),
    }
    for field, expected in expected_hashes.items():
        if payload.get(field) != expected:
            raise ValueError(f"frozen hash mismatch: {field}")
    cells = payload["cells"]
    if sorted(cell.get("cell") for cell in cells) != list(range(32)):
        raise ValueError("factorial cells must be unique and complete")
    for cell in cells:
        if len(cell.get("rows", ())) != payload["scenes_per_cell"]:
            raise ValueError(f"cell {cell.get('cell')} has an invalid scene count")
        for row in cell["rows"]:
            for method in ("refit", "simple", "dense"):
                values = row.get("scores", {}).get(method, {})
                if set(values) != {"reference", "opposed"} or not all(
                        np.isfinite(float(value)) for value in values.values()):
                    raise ValueError("nonfinite or incomplete method score")


def auc_lower_reference(reference, opposed):
    reference, opposed = np.asarray(reference, float), np.asarray(opposed, float)
    values = np.concatenate((-reference, -opposed))
    ranks = rankdata(values, method="average")
    n_reference, n_opposed = len(reference), len(opposed)
    rank_reference = ranks[:n_reference].sum()
    return float((rank_reference - n_reference * (n_reference + 1) / 2)
                 / (n_reference * n_opposed))


def paired_accuracy(reference, opposed, tolerance=1e-12):
    reference, opposed = np.asarray(reference, float), np.asarray(opposed, float)
    difference = opposed - reference
    return float(np.mean((difference > tolerance) + 0.5 * (np.abs(difference) <= tolerance)))


def metric_arrays(cell):
    output = {}
    for method in ("refit", "simple", "dense"):
        output[method] = (
            np.asarray([row["scores"][method]["reference"] for row in cell["rows"]], float),
            np.asarray([row["scores"][method]["opposed"] for row in cell["rows"]], float),
        )
    return output


def summarize_from_indices(arrays, index):
    result = {}
    for method, (reference, opposed) in arrays.items():
        selected_reference, selected_opposed = reference[index], opposed[index]
        result[method] = {"auc": auc_lower_reference(selected_reference, selected_opposed),
                          "paired_accuracy": paired_accuracy(selected_reference, selected_opposed)}
    result["dense_minus_simple_auc"] = result["dense"]["auc"] - result["simple"]["auc"]
    return result


def class_valid(regime, metrics, ci):
    if regime == "IDENTIFIABILITY_FAIL":
        return ci["refit"]["paired_accuracy"]["ci90"][0] >= 0.45 and \
            ci["refit"]["paired_accuracy"]["ci90"][1] <= 0.55
    if regime in ("ABSTAIN_GAUGE", "ABSTAIN_OBSERVATION"):
        return ci["dense"]["paired_accuracy"]["ci95"][1] <= 0.60
    if regime == "SIMPLE_SUFFICIENT":
        return metrics["simple"]["auc"] >= 0.80 and ci["simple"]["auc"]["ci95"][0] > 0.70
    if regime == "DENSE_POTENTIAL":
        return (metrics["dense"]["auc"] >= 0.80
                and ci["dense"]["auc"]["ci95"][0] > 0.70
                and ci["simple"]["paired_accuracy"]["ci90"][0] >= 0.45
                and ci["simple"]["paired_accuracy"]["ci90"][1] <= 0.55
                and ci["dense_minus_simple_auc"]["ci95"][0] > 0.0)
    if regime == "BELOW_RESOLUTION":
        return (ci["simple"]["auc"]["ci95"][1] <= 0.70
                and ci["dense"]["auc"]["ci95"][1] <= 0.70)
    raise ValueError(regime)


def intervals(samples):
    samples = np.asarray(samples, float)
    return {"ci90": np.quantile(samples, [0.05, 0.95]).astype(float).tolist(),
            "ci95": np.quantile(samples, [0.025, 0.975]).astype(float).tolist()}


def recommendation_for_regime(regime):
    if regime == "SIMPLE_SUFFICIENT":
        return "simple"
    if regime == "DENSE_POTENTIAL":
        return "dense"
    return "abstain"


def baseline_recommendations(cell, majority):
    factors = cell["factors"]
    return {
        "task_only": "simple" if factors["task"] == "translation" else "dense",
        "visibility_only": "abstain" if factors["visibility"] == "poor" else "dense",
        "dense_snr_only": ("dense" if factors["reconstruction_quality"] == "good"
                           else "abstain"),
        "majority": majority,
    }


def utility(method, metrics):
    if method == "abstain":
        return 0.0
    return 2.0 * metrics[method]["paired_accuracy"] - 1.0


def analyze(payload):
    validate_payload(payload)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    cells = payload["cells"]
    predicted_counts = Counter(cell["prediction"]["regime"] for cell in cells)
    recommendation_counts = Counter(
        recommendation_for_regime(cell["prediction"]["regime"]) for cell in cells)
    majority = recommendation_counts.most_common(1)[0][0]
    cell_results, boot_valid, cell_boot_metrics = [], defaultdict(list), []
    utilities = defaultdict(list)

    for cell in cells:
        arrays = metric_arrays(cell)
        count = len(cell["rows"])
        point = summarize_from_indices(arrays, np.arange(count))
        samples = []
        for _ in range(BOOTSTRAP_REPEATS):
            index = rng.randint(0, count, count)
            samples.append(summarize_from_indices(arrays, index))
        ci = {}
        for method in ("refit", "simple", "dense"):
            ci[method] = {}
            for metric in ("auc", "paired_accuracy"):
                ci[method][metric] = intervals([item[method][metric] for item in samples])
        ci["dense_minus_simple_auc"] = intervals(
            [item["dense_minus_simple_auc"] for item in samples])
        cell_boot_metrics.append(samples)
        regime = cell["prediction"]["regime"]
        valid = class_valid(regime, point, ci)
        for bootstrap_index, item in enumerate(samples):
            # Per-replicate percentile intervals are unavailable; evaluate point inequalities and
            # preserve the exact TOST equivalence for the algebraic tie class.
            if regime == "IDENTIFIABILITY_FAIL":
                replicate_valid = 0.45 <= item["refit"]["paired_accuracy"] <= 0.55
            elif regime in ("ABSTAIN_GAUGE", "ABSTAIN_OBSERVATION"):
                replicate_valid = item["dense"]["paired_accuracy"] <= 0.60
            elif regime == "SIMPLE_SUFFICIENT":
                replicate_valid = item["simple"]["auc"] >= 0.80
            elif regime == "DENSE_POTENTIAL":
                replicate_valid = (item["dense"]["auc"] >= 0.80
                                   and 0.45 <= item["simple"]["paired_accuracy"] <= 0.55
                                   and item["dense_minus_simple_auc"] > 0)
            else:
                replicate_valid = (item["simple"]["auc"] <= 0.70
                                   and item["dense"]["auc"] <= 0.70)
            boot_valid[(regime, bootstrap_index)].append(float(replicate_valid))

        predictor_method = recommendation_for_regime(regime)
        utilities["predictor"].append(utility(predictor_method, point))
        baselines = baseline_recommendations(cell, majority)
        for name, method in baselines.items():
            utilities[name].append(utility(method, point))
        oracle_method = max(("abstain", "simple", "dense"), key=lambda item: utility(item, point))
        utilities["oracle"].append(utility(oracle_method, point))
        cell_results.append({"cell": cell["cell"], "factors": cell["factors"],
                             "prediction": cell["prediction"], "metrics": point,
                             "intervals": ci, "class_valid": bool(valid),
                             "recommendation": predictor_method,
                             "baseline_recommendations": baselines,
                             "oracle_recommendation": oracle_method})

    class_validity = {}
    for regime in CLASSES:
        selected = [row for row in cell_results if row["prediction"]["regime"] == regime]
        class_validity[regime] = {"n_cell": len(selected),
                                  "valid_fraction": float(np.mean([row["class_valid"] for row in selected]))}
    macro_point = float(np.mean([class_validity[name]["valid_fraction"] for name in CLASSES]))
    macro_boot = []
    for bootstrap_index in range(BOOTSTRAP_REPEATS):
        macro_boot.append(np.mean([
            np.mean(boot_valid[(regime, bootstrap_index)]) for regime in CLASSES
        ]))

    utility_summary = {}
    predictor_boot = []
    risk_boot = []
    baseline_delta_boot = defaultdict(list)
    for bootstrap_index in range(BOOTSTRAP_REPEATS):
        predictor_at_boot = []
        risk_at_boot = []
        baseline_at_boot = defaultdict(list)
        for cell_index, row in enumerate(cell_results):
            metrics = cell_boot_metrics[cell_index][bootstrap_index]
            predictor_method = row["recommendation"]
            predictor_at_boot.append(utility(predictor_method, metrics))
            if predictor_method != "abstain":
                risk_at_boot.append(1.0 - metrics[predictor_method]["paired_accuracy"])
            for name, method in row["baseline_recommendations"].items():
                baseline_at_boot[name].append(utility(predictor_method, metrics)
                                              - utility(method, metrics))
        predictor_boot.append(float(np.mean(predictor_at_boot)))
        risk_boot.append(float(np.mean(risk_at_boot)) if risk_at_boot else 0.0)
        for name, values in baseline_at_boot.items():
            baseline_delta_boot[name].append(float(np.mean(values)))

    for name, values in utilities.items():
        values = np.asarray(values)
        summary = {"mean": float(values.mean())}
        if name == "predictor":
            summary["ci95"] = np.quantile(predictor_boot, [0.025, 0.975]).astype(float).tolist()
        if name not in ("predictor", "oracle"):
            summary["predictor_minus_baseline_ci95"] = np.quantile(
                baseline_delta_boot[name], [0.025, 0.975]).astype(float).tolist()
        utility_summary[name] = summary

    decided_rows = [row for row in cell_results if row["recommendation"] != "abstain"]
    incorrect = np.mean([
        1.0 - row["metrics"][row["recommendation"]]["paired_accuracy"]
        for row in decided_rows]) if decided_rows else 0.0
    incorrect_ci = np.quantile(risk_boot, [0.025, 0.975]).astype(float).tolist()
    efficacy = (macro_point >= 0.80 and np.quantile(macro_boot, 0.025) > 0.70)
    safety = (incorrect <= 0.10 and incorrect_ci[1] <= 0.12
              and utility_summary["predictor"]["ci95"][0] >= 0.0)
    baseline_gate = all(
        utility_summary[name]["predictor_minus_baseline_ci95"][0] > 0
        for name in ("task_only", "visibility_only", "dense_snr_only", "majority"))
    return {
        "schema": "route_b_fresh_factorial_analysis_v2",
        "analyzer_source_sha256": source_hash(Path(__file__)),
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_repeats": BOOTSTRAP_REPEATS,
        "predicted_class_counts": dict(predicted_counts),
        "class_validity": class_validity,
        "macro_class_validity": {"point": macro_point,
                                 "ci95": np.quantile(macro_boot, [0.025, 0.975]).astype(float).tolist()},
        "utility": utility_summary,
        "decided_cell_count": len(decided_rows),
        "incorrect_decision_rate": {"point": float(incorrect), "ci95": incorrect_ci},
        "gates": {"efficacy": bool(efficacy), "safety": bool(safety),
                  "beats_all_nonoracle_baselines": bool(baseline_gate),
                  "overall": bool(efficacy and safety and baseline_gate)},
        "cells": cell_results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    input_sha256 = source_hash(args.input)
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    result = analyze(payload)
    result["input_sha256"] = input_sha256
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "macro_class_validity", "utility", "incorrect_decision_rate", "gates")}, indent=2))


if __name__ == "__main__":
    main()
