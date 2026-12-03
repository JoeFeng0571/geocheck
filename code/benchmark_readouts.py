"""CPU microbenchmark for the frozen TYO-L readouts at 600 points."""

import argparse
import json
import platform
import time

import numpy as np

from run_dexycb_boundary import dense_score
from run_tyol_replication import moment_distance


def moment234_score(predicted, observed):
    return sum(moment_distance(predicted, observed, order) for order in (2, 3, 4))


def timings(function, left, right, repeats):
    for _ in range(10):
        function(left, right)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        function(left, right)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "median_ms": float(np.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", type=int, default=600)
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260720)
    args = parser.parse_args()
    if args.points < 10 or args.repeats < 10:
        raise ValueError("points and repeats must both be at least 10")

    rng = np.random.default_rng(args.seed)
    left = rng.normal(size=(args.points, 3))
    right = left + rng.normal(scale=0.02, size=left.shape)
    result = {
        "schema": "geocheck_readout_cpu_microbenchmark_v1",
        "points_per_cloud": args.points,
        "repeats": args.repeats,
        "seed": args.seed,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "dense_symmetric_trimmed_chamfer": timings(dense_score, left, right, args.repeats),
        "moment234": timings(moment234_score, left, right, args.repeats),
        "complexity_note": {
            "dense": "two cKDTree nearest-neighbor queries; O(n log n) typical time, O(n) storage",
            "moment234": "fixed order 2--4 tensors; O(n) time and O(n) temporary storage",
        },
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
