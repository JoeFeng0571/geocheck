"""Fine-angle resolution sensitivity: the frozen T-LESS/TYO-L pipelines at 10 degrees.

Exploratory. Governed by PREREG_FINE_ANGLE_20260722.md.

This script does not edit either frozen runner. It asserts their recorded hashes, rebinds one
module-level constant, and verifies the realized angle before any scene is read -- because
`run_tyol_replication` imports `ROTATION` by value while importing `candidate_deltas` by
reference, so the patch reaching TYO-L is a property of Python scoping, not something to assume.

The emitted `schema` string is deliberately left untouched: both frozen analysis scripts hard-check
it, and the protocol commits to running them unmodified. The fine-angle run is distinguished by
`fine_angle_degrees` and by the output filename, not by mutating a field someone else validates.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import run_tless_boundary as tless
import run_tyol_replication as tyol

# Full SHA-256 of the runners as recorded inside the 20-degree artifacts. Verified against the
# artifacts, not transcribed from a truncated display.
FROZEN = {
    "run_tless_boundary.py":
        "0d707e2a9f9049d87d6f8f7e23685bbcd787ae8b63cd26c37d44dec34da606ab",
    "run_tyol_replication.py":
        "72b7a40bf66848082dbb9dd46202e8841e80e9ef8ac233951ba74abbe5e1f610",
}
FINE_DEGREES = 10.0
EXCLUSION_LIMIT = 0.20          # protocol Outcome C


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assert_frozen_runners():
    """Refuse to run against a modified runner."""
    here = Path(__file__).resolve().parent
    for name, expected in FROZEN.items():
        actual = sha256(here / name)
        if actual != expected:
            raise SystemExit("frozen runner changed: %s\n  expected %s\n  actual   %s"
                             % (name, expected, actual))


def realized_degrees(module):
    """Recover the rotation magnitude the candidate constructor actually produces.

    Read back out of the returned transforms rather than trusting the constant, so a patch that
    failed to reach a module is caught here instead of being discovered in the numbers.
    """
    center = np.array([0.1, -0.2, 0.7])
    angles = []
    for _name, task, delta in module.candidate_deltas(center):
        if task != "rotation":
            continue
        trace = np.clip((np.trace(np.asarray(delta, float)[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
        angles.append(float(np.degrees(np.arccos(trace))))
    if not angles:
        raise SystemExit("no rotation candidates produced")
    return angles


def summarize(label, result, out):
    rotation_rows = [r for r in result["rows"] if r.get("task") == "rotation"]
    excluded = sum(len(pair.get("excluded_candidates", []))
                   for scene in result["scenes"] for pair in scene["pairs"])
    denominator = len(rotation_rows) + excluded
    rate = round(excluded / denominator, 4) if denominator else None
    return {
        "dataset": label,
        "output": str(out),
        "qualified_scenes": result["qualified_scene_count"],
        "rotation_comparisons": len(rotation_rows),
        "excluded_rotation_candidates": excluded,
        "exclusion_rate": rate,
        "outcome_c_degenerate": bool(rate is not None and rate > EXCLUSION_LIMIT),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True,
                        help="default BOP root for both datasets")
    parser.add_argument("--tless-root", type=Path, default=None,
                        help="override; expects tless/ and test_primesense/ beneath it")
    parser.add_argument("--tyol-root", type=Path, default=None,
                        help="override; expects tyol/ and the split directory beneath it")
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--dataset", choices=("tless", "tyol", "both"), default="both")
    args = parser.parse_args()

    assert_frozen_runners()

    before = realized_degrees(tless)
    tless.ROTATION = np.deg2rad(FINE_DEGREES)
    # tyol imports candidate_deltas by reference, so this checks the code path tyol actually calls
    for module, label in ((tless, "tless"), (tyol, "tyol")):
        got = realized_degrees(module)
        if not np.allclose(got, FINE_DEGREES, atol=1e-6):
            raise SystemExit("patch did not reach %s: realized %s, expected %.3f degrees"
                             % (label, sorted(set(np.round(got, 4))), FINE_DEGREES))
    print(json.dumps({"realized_degrees_before_patch": sorted(set(np.round(before, 4))),
                      "realized_degrees_after_patch": FINE_DEGREES,
                      "rotation_candidates_per_pair": len(before)}, indent=2))

    repo = Path(__file__).resolve().parents[1]
    protocol = sha256(repo / "PREREG_FINE_ANGLE_20260722.md")
    args.outdir.mkdir(parents=True, exist_ok=True)

    jobs = [("tless", tless, args.tless_root or args.root),
            ("tyol", tyol, args.tyol_root or args.root)]
    if args.dataset != "both":
        jobs = [job for job in jobs if job[0] == args.dataset]

    for label, module, root in jobs:
        result = module.run(root)
        result["fine_angle_degrees"] = FINE_DEGREES
        result["fine_angle_protocol_sha256"] = protocol
        result["fine_angle_wrapper_sha256"] = sha256(Path(__file__))
        result["exploratory"] = True
        out = args.outdir / ("results_20260722_%s_fine10.json" % label)
        out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(summarize(label, result, out), indent=2))


if __name__ == "__main__":
    main()
