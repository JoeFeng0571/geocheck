"""Post-hoc capacity sweep for the G1 anomaly (PREREG_GOALCOND_CAPACITY_20260721.md).

Imports the frozen goal-conditioned runner and overrides ONLY the classifier constructor, so
placeyaw_goalcond.py stays byte-identical to the copy whose SHA-256 is recorded inside the
existing artifacts. Everything else -- folds, seeds, keep count, policy seeds, evaluation budget,
the byte-identity-gated online artifact -- is reused unchanged.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import placeyaw_goalcond as G  # noqa: E402

CAPACITIES = (8, 16, 32)
ARMS = ("G0", "G1")
BOOTSTRAP_SEED = 20260721
BASELINE_DELTA = -0.152  # G1@8 - G0@8, from the executed control


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def install_capacity(model_dim):
    """dim_feedforward tracks model_dim so the sweep moves one axis, not two."""
    def make_classifier(classifier_type, input_dim):
        return classifier_type(input_dim, model_dim=model_dim, num_heads=2, num_layers=2,
                               max_seq_len=G.TRAJECTORY_STEPS, dropout_prob=0.3,
                               dim_feedforward=model_dim).to(G.DEVICE)
    G.make_classifier = make_classifier


def run(c01, arm, capacity, online, probe, official_repo, outdir, tag="full"):
    if capacity not in CAPACITIES:
        raise ValueError("capacity must be one of %s" % (CAPACITIES,))
    install_capacity(capacity)
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    sel = outdir / ("cap_selection_%s_d%d.npz" % (arm, capacity))
    ev = outdir / ("cap_evaluation_%s_d%d.json" % (arm, capacity))

    sel_info = G.select(c01, arm, online, probe, official_repo, sel, tag)
    ev_info = G.evaluate(c01, sel, ev, tag)

    payload = json.loads(ev.read_text(encoding="utf-8"))
    payload["capacity_model_dim"] = capacity
    payload["capacity_dim_feedforward"] = capacity
    payload["sweep_runner_sha256"] = sha256(__file__)
    payload["sweep_protocol_sha256"] = sha256(
        Path(__file__).resolve().parents[1] / "PREREG_GOALCOND_CAPACITY_20260721.md")
    payload["tier"] = "post-hoc diagnostic; not a preregistered confirmation"
    ev.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {"arm": arm, "model_dim": capacity, "rates_mean": payload["rates_mean"],
            "selection_purity": payload["selection_purity"],
            "folds_auroc": [f["heldout_auroc"] for f in payload["classifier_folds"]],
            "demo_labels_read": sel_info["demo_labels_read"]}


def paired(a, b):
    """delta = G1 - G0 per seed; negative means the true goal loses to its own placebo."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    draws = d[rng.randint(0, len(d), size=(100000, len(d)))].mean(1)
    nz = d[np.abs(d) > 1e-12]
    pos = int(np.sum(nz > 0))
    p = float(binomtest(pos, len(nz), 0.5, alternative="two-sided").pvalue) if len(nz) else 1.0
    return {"delta_mean": float(d.mean()),
            "delta_ci95": np.percentile(draws, [2.5, 97.5]).astype(float).tolist(),
            "sign_test_p": p, "seeds_G1_higher": pos, "nonzero_seeds": int(len(nz))}


def analyze(evaluations, baseline_g0, baseline_g1, output):
    """Apply the preregistered three-way reading (PREREG sec.4) mechanically."""
    rates = {}
    for path in evaluations:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        rates[(d["arm"], int(d["capacity_model_dim"]))] = d["rates_all"]
    rates[("G0", 8)] = json.loads(Path(baseline_g0).read_text(encoding="utf-8"))["rates_all"]
    rates[("G1", 8)] = json.loads(Path(baseline_g1).read_text(encoding="utf-8"))["rates_all"]

    levels, deltas = [], {}
    for c in CAPACITIES:
        if ("G0", c) in rates and ("G1", c) in rates:
            levels.append(c)
            deltas[c] = paired(rates[("G1", c)], rates[("G0", c)])
    if len(levels) < 2:
        raise RuntimeError("need at least two capacity levels; have %s" % levels)

    seq = [deltas[c]["delta_mean"] for c in levels]
    rising = all(y > x for x, y in zip(seq, seq[1:]))
    falling = all(y < x for x, y in zip(seq, seq[1:]))
    covers_base = all(d["delta_ci95"][0] <= BASELINE_DELTA <= d["delta_ci95"][1]
                      for d in deltas.values())
    top = deltas[levels[-1]]

    if rising and top["delta_ci95"][1] > 0:
        verdict, why = "capacity_supported", (
            "the true-goal arm rises toward or above its matched placebo as capacity grows")
    elif falling:
        verdict, why = "overfitting_supported", (
            "the true-goal arm falls further below its matched placebo as capacity grows; "
            "held-out-fold early stopping did not prevent it")
    elif covers_base and not (rising or falling):
        verdict, why = "variance_not_excluded", (
            "no monotone trend and every level's interval covers the executed delta; "
            "the anomaly remains unexplained")
    else:
        verdict, why = "indeterminate", "the pattern matches none of the preregistered readings"

    payload = {"schema": "placeyaw_capacity_sweep_v1",
               "tier": "post-hoc diagnostic; not a preregistered confirmation",
               "sweep_runner_sha256": sha256(__file__),
               "baseline_delta_at_d8": BASELINE_DELTA,
               "levels": levels,
               "delta_by_capacity": {str(c): deltas[c] for c in levels},
               "arm_rates_mean": {"%s@%d" % (a, c): float(np.mean(v))
                                  for (a, c), v in sorted(rates.items())},
               "monotone_rising": rising, "monotone_falling": falling,
               "verdict": verdict, "verdict_rationale": why}
    Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {"levels": levels,
            "delta": {c: round(deltas[c]["delta_mean"], 4) for c in levels},
            "verdict": verdict, "rationale": why}


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="stage", required=True)
    r = sub.add_parser("run")
    r.add_argument("--c01", type=Path, required=True)
    r.add_argument("--arm", required=True, choices=ARMS)
    r.add_argument("--capacity", type=int, required=True, choices=CAPACITIES)
    r.add_argument("--online", type=Path, required=True)
    r.add_argument("--probe", type=Path, required=True)
    r.add_argument("--official-repo", type=Path, required=True)
    r.add_argument("--outdir", type=Path, required=True)
    r.add_argument("--tag", default="full")
    a = sub.add_parser("analyze")
    a.add_argument("--evaluations", type=Path, nargs="+", required=True)
    a.add_argument("--baseline-g0", type=Path, required=True)
    a.add_argument("--baseline-g1", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.stage == "run":
        out = run(args.c01, args.arm, args.capacity, args.online, args.probe,
                  args.official_repo, args.outdir, args.tag)
    else:
        out = analyze(args.evaluations, args.baseline_g0, args.baseline_g1, args.output)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
