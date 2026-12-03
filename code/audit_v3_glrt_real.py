"""Audit a candidate-independent best-fit reference on real-image rotation ladders.

T_star is fitted once on anchor points by the source experiment.  Both T_star and every candidate are
then scored on held-out points.  This differs from candidate-wise correction, which is class-invariant.
The script reports excess loss and loss ratios; it does not invent a null FPR because the cache contains
no repeated correct commands around T_star.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def describe(values):
    values = np.asarray(values, float)
    return {
        "median": float(np.median(values)),
        "q25": float(np.quantile(values, 0.25)),
        "q75": float(np.quantile(values, 0.75)),
    }


def audit(path, weld_gate):
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = [row for row in data["per_episode"]
            if float(row["weld_resid"]) <= weld_gate and int(row["n_good"]) >= 30]
    angles = [int(angle) for angle in data["summary"]["thetas"]]
    curves = []
    for angle in angles:
        base = np.asarray([row["cert_true"] for row in rows], float)
        candidate = np.asarray([row[f"cert_rot{angle}"] for row in rows], float)
        static = np.asarray([row["raw_static"] for row in rows], float)
        radius = np.asarray([row["rms_radius"] for row in rows], float)
        ratio = candidate / np.maximum(base, 1e-12)
        excess_metric = (candidate - base) * static
        excess_radius = excess_metric / np.maximum(radius, 1e-12)
        tolerance = 1e-9 * radius / np.maximum(static, 1e-12)
        pairwise = float(np.mean(candidate > base + tolerance)) + 0.5 * float(
            np.mean(np.abs(candidate - base) <= tolerance))
        curves.append({
            "angle_deg": angle,
            "pairwise_accuracy": pairwise,
            "loss_ratio": describe(ratio),
            "excess_metric": describe(excess_metric),
            "excess_over_radius": describe(excess_radius),
            "reject_rate_by_ratio_margin": {
                str(margin): float(np.mean(ratio > 1.0 + margin))
                for margin in (0.0, 0.05, 0.1, 0.25, 0.5, 1.0)
            },
        })
    return {
        "n_input": len(data["per_episode"]),
        "n_decided": len(rows),
        "coverage": len(rows) / len(data["per_episode"]),
        "angles_deg": angles,
        "curve": curves,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", action="append", required=True,
                        help="name=path; repeat for each dataset")
    parser.add_argument("--weld-gate", type=float, default=0.02)
    parser.add_argument("--output", type=Path, default=Path("audit_v3_glrt_real_results.json"))
    args = parser.parse_args()
    results = {}
    for specification in args.dataset:
        name, path = specification.split("=", 1)
        results[name] = audit(Path(path), args.weld_gate)
    output = {
        "protocol": {
            "reference": "T_star fitted once on anchors, all losses evaluated on held-out points",
            "distinction": "not candidate-wise corrective registration",
            "weld_gate": args.weld_gate,
            "limitation": "no absolute null FPR is identifiable from this rotation-dose cache",
        },
        "datasets": results,
    }
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    for name, result in results.items():
        print(f"{name}: coverage {result['coverage']:.3f} ({result['n_decided']}/{result['n_input']})")
        for row in result["curve"]:
            print(f"  {row['angle_deg']:>2} deg: pair {row['pairwise_accuracy']:.3f}, "
                  f"ratio med {row['loss_ratio']['median']:.3f}, "
                  f"excess/r med {row['excess_over_radius']['median']:.4f}, "
                  f"P(ratio>1.1) {row['reject_rate_by_ratio_margin']['0.1']:.3f}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
