#!/usr/bin/env python3
"""
Analysis for PREREG_ALIGNPOSE_COLLAPSE_20260725 (+ Amendments 1, 2).

Primary endpoint: paired difference acc(pre-refine, i=0) - acc(post-refine, i=30),
bootstrapped over OBJECT clusters, reported per perturbation magnitude and at BOTH tie thresholds
(frozen 1e-6 and noise-corrected 2e-4). Where the two thresholds disagree, the weaker verdict holds.
"""
import json, sys
from collections import defaultdict
import numpy as np

LADDER = [0, 5, 30, 120, 300]
THRESHOLDS = [("frozen_1e-6", 1e-6), ("noise_2e-4", 2e-4)]
BOOT_N, BOOT_SEED = 10000, 20260725


def tie_aware(s_ref, s_opp, eps):
    if abs(s_ref - s_opp) < eps:
        return 0.5
    return 1.0 if s_ref > s_opp else 0.0


def boot_ci(per_obj_vals, rng, n=BOOT_N):
    """Cluster bootstrap: resample objects, average their per-object means."""
    objs = sorted(per_obj_vals)
    if len(objs) < 2:
        return None, None
    means = np.array([np.mean(per_obj_vals[o]) for o in objs])
    idx = rng.integers(0, len(objs), size=(n, len(objs)))
    draws = means[idx].mean(axis=1)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def main(path):
    d = json.loads(open(path).read())
    rows = [r for r in d["rows"] if not r.get("failed")]
    n_failed = d.get("n_failed", 0)
    print(f"rows={len(rows)} usable, failed_refinements={n_failed}")
    print(f"objects={sorted({r['object_id'] for r in rows})}")
    print(f"scenes={sorted({r['scene_id'] for r in rows})}")

    out = {"source": path, "n_rows": len(rows), "n_failed": n_failed, "results": {}}

    for tname, eps in THRESHOLDS:
        print(f"\n{'='*72}\nTIE THRESHOLD: {tname} ({eps:g})\n{'='*72}")
        out["results"][tname] = {}

        for mode in ("rot", "tra"):
            mags = sorted({r["mag"] for r in rows if r["mode"] == mode})
            for mag in mags:
                sub = [r for r in rows if r["mode"] == mode and r["mag"] == mag]
                if not sub:
                    continue
                key = f"{mode}_{mag}"
                acc_by_i, per_obj_by_i = {}, {}
                for i in LADDER:
                    per_obj = defaultdict(list)
                    for r in sub:
                        per_obj[r["object_id"]].append(
                            tie_aware(r[f"s_ref_i{i}"], r[f"s_opp_i{i}"], eps))
                    per_obj_by_i[i] = per_obj
                    acc_by_i[i] = float(np.mean([np.mean(v) for v in per_obj.values()]))

                # primary: paired per-candidate difference pre(i=0) vs released(i=30)
                per_obj_diff = defaultdict(list)
                for r in sub:
                    a0 = tie_aware(r["s_ref_i0"], r["s_opp_i0"], eps)
                    a30 = tie_aware(r["s_ref_i30"], r["s_opp_i30"], eps)
                    per_obj_diff[r["object_id"]].append(a0 - a30)
                rng = np.random.default_rng(BOOT_SEED)
                lo, hi = boot_ci(per_obj_diff, rng)
                diff = float(np.mean([np.mean(v) for v in per_obj_diff.values()]))

                rng2 = np.random.default_rng(BOOT_SEED + 1)
                lo30, hi30 = boot_ci(per_obj_by_i[30], rng2)

                ladder_str = "  ".join(f"i{i}={acc_by_i[i]:.3f}" for i in LADDER)
                print(f"\n{mode} ±{mag}  (n={len(sub)}, objects={len(per_obj_diff)})")
                print(f"  ladder: {ladder_str}")
                print(f"  pre-post diff = {diff:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]"
                      if lo is not None else f"  pre-post diff = {diff:+.4f} (CI n/a)")
                print(f"  post-refine (released i=30) acc = {acc_by_i[30]:.3f}"
                      + (f"  95% CI [{lo30:.3f}, {hi30:.3f}]" if lo30 is not None else ""))

                verdict = "RED_no_collapse"
                if lo is not None and lo > 0:
                    verdict = "GREEN_collapse" if (hi30 is not None and hi30 >= 0.5 >= lo30) \
                        else "AMBER_partial"
                print(f"  verdict: {verdict}")

                out["results"][tname][key] = dict(
                    n=len(sub), n_objects=len(per_obj_diff),
                    ladder={f"i{i}": acc_by_i[i] for i in LADDER},
                    diff=diff, diff_ci=[lo, hi],
                    post_acc=acc_by_i[30], post_ci=[lo30, hi30],
                    verdict=verdict)

    # overall verdict = weaker of the two thresholds, at the smallest rotation
    small = f"rot_{min(r['mag'] for r in rows if r['mode']=='rot')}"
    vs = [out["results"][t][small]["verdict"] for t, _ in THRESHOLDS if small in out["results"][t]]
    order = {"RED_no_collapse": 0, "AMBER_partial": 1, "GREEN_collapse": 2}
    out["overall_verdict_smallest_rotation"] = min(vs, key=lambda v: order[v]) if vs else None
    print(f"\n{'='*72}")
    print("OVERALL (smallest rotation, weaker of both thresholds):",
          out["overall_verdict_smallest_rotation"])

    op = path.replace(".json", "_analysis.json")
    open(op, "w").write(json.dumps(out, indent=1))
    print("wrote", op)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/ap_full.json")
