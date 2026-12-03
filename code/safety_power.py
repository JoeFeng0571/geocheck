"""Exact one-sided binomial bounds for zero/rare cluster-level safety events."""

import argparse
import json

from scipy.stats import beta


def clopper_pearson_upper(events, trials, alpha=0.05):
    if not isinstance(events, int) or not isinstance(trials, int):
        raise ValueError("events and trials must be integers")
    if trials <= 0 or not 0 <= events <= trials:
        raise ValueError("require 0 <= events <= trials and trials > 0")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    if events == trials:
        return 1.0
    return float(beta.ppf(1.0 - alpha, events + 1, trials - events))


def zero_event_table(cluster_counts=(20, 40, 60, 100, 300), alpha=0.05):
    return [{"independent_clusters": int(count),
             "zero_event_one_sided_upper": clopper_pearson_upper(0, int(count), alpha)}
            for count in cluster_counts]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clusters", nargs="+", type=int, default=[20, 40, 60, 100, 300])
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    print(json.dumps({"event": "at_least_one_wrong_verification_in_a_cluster",
                      "alpha": args.alpha,
                      "table": zero_event_table(args.clusters, args.alpha)}, indent=2))


if __name__ == "__main__":
    main()
