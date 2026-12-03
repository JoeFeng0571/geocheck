"""Build the compact, provenance-bearing empirical boundary map from frozen analyses."""

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(visible_path, opaque_path, controlled_path):
    visible = json.loads(Path(visible_path).read_text(encoding="utf-8"))
    opaque = json.loads(Path(opaque_path).read_text(encoding="utf-8"))
    controlled = json.loads(Path(controlled_path).read_text(encoding="utf-8"))
    if visible["base_geometry_coverage"]["overall"]["n"] != 411:
        raise ValueError("unexpected visible-support population")
    if opaque["coverage"]["overall"]["n"] != 384:
        raise ValueError("unexpected opaque-containment population")
    map_payload = {
        "schema": "geocheck_empirical_boundary_map_v1",
        "natural_rollout_population": 795,
        "sources": {
            "visible_support": {"path": str(visible_path), "sha256": sha256(visible_path)},
            "opaque_containment": {"path": str(opaque_path), "sha256": sha256(opaque_path)},
            "controlled_self_camera": {"path": str(controlled_path), "sha256": sha256(controlled_path)},
        },
        "controlled_observable_injected": {
            "unit": "scene",
            "translation_4cm": {
                "surface_auroc": controlled["translation"]["0.04"]["surface"]["auroc"],
                "joint_auroc": controlled["translation"]["0.04"]["combined"]["auroc"],
                "joint_minus_surface": controlled["translation"]["0.04"]
                    ["combined_minus_surface_bootstrap"],
            },
            "interpretation": "negative evidence can add information when the violation is observable",
        },
        "natural_visible_support": {
            "population": visible["base_geometry_coverage"]["overall"]["n"],
            "scored": visible["n_scored"],
            "coverage": visible["supported_coverage"],
            "auroc": {name: visible["pooled"][name]["auroc"]
                      for name in ("centroid", "surface", "strong_heuristic", "dense_joint")},
            "dense_minus_strong_heuristic": visible["session_bootstrap"]
                ["dense_minus_strong_heuristic"],
            "interpretation": "no demonstrated dense increment over a task-matched simple statistic",
        },
        "natural_opaque_containment": {
            "population": opaque["coverage"]["overall"]["n"],
            "scored": opaque["n_scored"],
            "coverage": opaque["coverage"],
            "auroc": {name: opaque["pooled"][name]["auroc"]
                      for name in ("centroid", "surface", "free", "combined")},
            "joint_minus_surface": opaque["combined_minus_surface_session_bootstrap"],
            "interpretation": "unobservable free-space evidence degrades the surface reading",
        },
        "claim_limit": ("These are development datasets and establish a measured boundary, not a "
                        "universal impossibility theorem."),
    }
    if (map_payload["natural_visible_support"]["population"]
            + map_payload["natural_opaque_containment"]["population"] != 795):
        raise ValueError("natural populations do not sum to 795")
    return map_payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--visible", type=Path,
                        default=Path("code_release/analyze_v3_strong_heuristic_results.json"))
    parser.add_argument("--opaque", type=Path,
                        default=Path("code_release/analyze_v3_deployable_real_results.json"))
    parser.add_argument("--controlled", type=Path,
                        default=Path("code_release/analyze_v3_selfcam_conformal_results.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.visible, args.opaque, args.controlled)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
