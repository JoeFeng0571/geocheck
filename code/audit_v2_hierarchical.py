"""Audit a task-contract (hierarchical) certificate on cached real-image experiments.

The translation contract is read from ``audit_v2_cached_real.py`` output.  The rotation contract is
evaluated by pairwise ranking of a true action against in-place rotations about the transported object
centroid.  Weld failures abstain, and centroid ties use a scale-aware tolerance.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def pair_scores(rows, key_true, key_wrong, tol_rel=1e-9):
    true = np.asarray([row[key_true] for row in rows], float)
    wrong = np.asarray([row[key_wrong] for row in rows], float)
    radius = np.asarray([row["rms_radius"] for row in rows], float)
    tie = np.abs(true - wrong) <= tol_rel * radius
    return ((true < wrong) & ~tie).astype(float) + 0.5 * tie.astype(float), tie


def floor_of(angles, values, target=0.75):
    for index, value in enumerate(values):
        if value >= target:
            if index == 0:
                return float(angles[0]), True
            x0, x1 = angles[index - 1:index + 1]
            y0, y1 = values[index - 1:index + 1]
            fraction = (target - y0) / (y1 - y0 + 1e-12)
            return float(x0 + fraction * (x1 - x0)), False
    return None, False


def bootstrap_curve(rows, angles, repeats, seed):
    rng = np.random.RandomState(seed)
    n = len(rows)
    curves, floors = [], []
    for _ in range(repeats):
        sampled = [rows[index] for index in rng.randint(0, n, n)]
        curve = [float(pair_scores(sampled, "cert_true", f"cert_rot{angle}")[0].mean())
                 for angle in angles]
        floor, edge = floor_of(angles, curve)
        curves.append(curve)
        # A missed crossing is right-censored beyond the sweep, not an infinite numeric value.
        floors.append(float(angles[0]) if edge else
                      (float(2 * angles[-1]) if floor is None else floor))
    curves = np.asarray(curves, float)
    return np.quantile(curves, [0.025, 0.975], axis=0), np.quantile(floors, [0.025, 0.975])


def audit_rotation(path, weld_gate, repeats, seed):
    data = json.loads(path.read_text(encoding="utf-8"))
    all_rows = data["per_episode"]
    rows = [row for row in all_rows
            if np.isfinite(float(row["weld_resid"])) and
            float(row["weld_resid"]) <= weld_gate and int(row["n_good"]) >= 30]
    angles = [int(value) for value in data["summary"]["thetas"]]
    curve, centroid, tie_fraction = [], [], []
    for angle in angles:
        cert, _ = pair_scores(rows, "cert_true", f"cert_rot{angle}")
        cent, ties = pair_scores(rows, "cen_true", f"cen_rot{angle}")
        curve.append(float(cert.mean()))
        centroid.append(float(cent.mean()))
        tie_fraction.append(float(ties.mean()))
    curve_ci, floor_ci = bootstrap_curve(rows, angles, repeats, seed)
    floor, floor_at_edge = floor_of(angles, curve)
    control_pass = all(abs(value - 0.5) < 1e-12 for value in centroid) and all(
        value > 0.99 for value in tie_fraction)
    return {
        "n_input": len(all_rows),
        "n_decided": len(rows),
        "n_abstained": len(all_rows) - len(rows),
        "coverage": len(rows) / len(all_rows),
        "angles_deg": angles,
        "dense_pairwise_accuracy": curve,
        "dense_pairwise_ci95": curve_ci.T.astype(float).tolist(),
        "centroid_pairwise_accuracy": centroid,
        "centroid_tie_fraction": tie_fraction,
        "centroid_identity_control_pass": control_pass,
        "floor_deg": floor,
        "floor_at_left_edge": floor_at_edge,
        "floor_bootstrap_ci95": floor_ci.astype(float).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--translation-audit", type=Path, required=True)
    parser.add_argument("--rotation", type=Path, action="append", required=True,
                        help="dataset=path; repeat for each real-image dataset")
    parser.add_argument("--output", type=Path, default=Path("audit_v2_hierarchical_results.json"))
    parser.add_argument("--weld-gate", type=float, default=0.02)
    parser.add_argument("--bootstrap-repeats", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260718)
    args = parser.parse_args()

    translation = json.loads(args.translation_audit.read_text(encoding="utf-8"))
    rotations = {}
    for index, specification in enumerate(args.rotation):
        if "=" not in str(specification):
            raise ValueError("--rotation must be dataset=path")
        name, path = str(specification).split("=", 1)
        rotations[name] = audit_rotation(
            Path(path), args.weld_gate, args.bootstrap_repeats, args.seed + index)

    result = {
        "protocol": {
            "construction": "task contract selects components before scoring",
            "position_contract": "translation component only",
            "pose_contract": "translation plus centered dense rotation component",
            "rule": "do not OR an irrelevant dense component into position-only tasks",
            "weld_gate": args.weld_gate,
            "abstention_is_not_rejection": True,
        },
        "position_contract_real_execution": {
            "source": str(args.translation_audit),
            "coverage": translation["coverage"],
            "centroid_component": translation["metrics"]["centroid"],
            "dense_component_diagnostic": translation["metrics"]["shape"],
            "unconditional_union_diagnostic": translation["metrics"]["combined"],
        },
        "pose_contract_real_images": rotations,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")

    position = result["position_contract_real_execution"]
    print("Hierarchical real-data audit")
    print(f"position contract: AUROC {position['centroid_component']['auroc']:.3f}, "
          f"FPR {position['centroid_component']['fpr']:.3f}, "
          f"TPR {position['centroid_component']['tpr']:.3f}")
    for name, values in rotations.items():
        floor = f"<{values['angles_deg'][0]}" if values["floor_at_left_edge"] else (
            f"{values['floor_deg']:.1f}" if values["floor_deg"] is not None else
            f">{values['angles_deg'][-1]}")
        print(f"{name:>8}: coverage {values['coverage']:.3f}, floor {floor} deg, "
              f"bootstrap95 [{values['floor_bootstrap_ci95'][0]:.1f}, "
              f"{values['floor_bootstrap_ci95'][1]:.1f}], "
              f"centroid-control={'PASS' if values['centroid_identity_control_pass'] else 'FAIL'}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
