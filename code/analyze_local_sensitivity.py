"""Local-stage sensitivity and design analyses on already-opened frozen outcomes.

SCOPE (binding): every analysis in this file reads only the frozen T-LESS/TYO-L raw
artifacts whose target outcomes were opened on 2026-07-20. Under
LOCAL_STAGE_ROUND3_FREEZE_20260721.md these are sensitivity or design analyses,
never new independent confirmations. Nothing here selects a metric, threshold,
or gate for any future dataset.

Analyses:
  A. TYO-L leave-two-largest-out scene-bootstrap CI for dense-minus-moment234.
  B. Ceiling audit: dense saturation and the per-scene/per-candidate anatomy of
     moment234 failures (data for the concentration-anatomy figure).
  C. Cross-dataset absolute-threshold transfer test (T-LESS -> TYO-L and back),
     with within-dataset split-conformal controls.
  D. Design power curves: scene clusters needed to detect a dense-minus-moment234
     increment under the observed zero-inflated scene heterogeneity.

Correctness, tie handling, and bootstrap are imported from the frozen analyzer
(analyze_dexycb_boundary) so the decision rule is byte-identical to the papers'.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_dexycb_boundary import bootstrap, correctness, paired_sequence_delta, sequence_values

SEED = 20260720
REPEATS = 10000
POWER_OUTER = 500
POWER_INNER = 1000
POWER_GRID_N = (5, 8, 10, 15, 20, 30, 40, 60)
POWER_GRID_DELTA = (0.03, 0.05, 0.07, 0.10)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rel_margin(score):
    reference, opposed = float(score["reference"]), float(score["opposed"])
    denom = max(abs(reference), abs(opposed), 1e-300)
    return (opposed - reference) / denom


# ---------------------------------------------------------------- A. leave-2-out

def leave_two_largest_out(tyol_rows):
    deltas = paired_sequence_delta(tyol_rows, "dense", "moment234", "rotation")
    ordered = sorted(deltas.items(), key=lambda kv: kv[1], reverse=True)
    dropped = [name for name, _ in ordered[:2]]
    kept = {name: value for name, value in deltas.items() if name not in dropped}
    rng = np.random.RandomState(SEED)
    boot = bootstrap(kept.values(), rng)
    values = np.asarray(list(kept.values()))
    positive = int(np.sum(values > 0))
    nonzero = int(np.sum(values != 0))
    from scipy.stats import binomtest
    p = float(binomtest(positive, nonzero, 0.5, alternative="greater").pvalue) if nonzero else 1.0
    return {"dropped_scenes": dropped,
            "dropped_values": [deltas[name] for name in dropped],
            "kept_n": len(kept), "bootstrap": boot,
            "directions": {"positive": positive, "zero": int(np.sum(values == 0)),
                           "negative": int(np.sum(values < 0)),
                           "sign_test_one_sided_p": p}}


def leave_k_largest_out(tyol_rows, max_k=4):
    """CI of the dense-minus-moment234 increment after dropping the k largest scenes."""
    deltas = paired_sequence_delta(tyol_rows, "dense", "moment234", "rotation")
    ordered = sorted(deltas.items(), key=lambda kv: kv[1], reverse=True)
    curve = {}
    for k in range(max_k + 1):
        kept = [value for _, value in ordered[k:]]
        rng = np.random.RandomState(SEED + k)
        curve[str(k)] = {"dropped": [name for name, _ in ordered[:k]],
                         **bootstrap(kept, rng)}
    return curve


# ---------------------------------------------------------------- B. ceiling anatomy

def ceiling_anatomy(tyol_rows, models_info):
    dense_scene = sequence_values(tyol_rows, "dense", "rotation")
    m234_scene = sequence_values(tyol_rows, "moment234", "rotation")
    per_scene = {}
    for row in tyol_rows:
        if row["task"] != "rotation":
            continue
        scene = row["sequence"]
        entry = per_scene.setdefault(scene, {"object_id": row["object_id"], "candidates": {}})
        entry["candidates"][f"{row['pair'][0]}-{row['pair'][1]}|{row['candidate']}"] = {
            "m234_correct": correctness(row["scores"]["moment234"]),
            "dense_correct": correctness(row["scores"]["dense"]),
            "m234_rel_margin": rel_margin(row["scores"]["moment234"]),
            "dense_rel_margin": rel_margin(row["scores"]["dense"]),
            "cov_rel_margin": rel_margin(row["scores"]["covariance"]),
        }
    anatomy = {}
    for scene, entry in sorted(per_scene.items()):
        info = models_info.get(str(entry["object_id"]), {})
        sizes = sorted([info.get("size_x", 0), info.get("size_y", 0), info.get("size_z", 0)])
        cands = entry["candidates"]
        wrong = sorted(c for c, v in cands.items() if v["m234_correct"] < 1.0)
        anatomy[scene] = {
            "object_id": entry["object_id"],
            "dense_scene_acc": dense_scene[scene],
            "m234_scene_acc": m234_scene[scene],
            "m234_wrong_candidates": wrong,
            "object_sizes_sorted_mm": sizes,
            "aspect_mid_over_min": (sizes[1] / sizes[0]) if sizes[0] else None,
            "aspect_max_over_mid": (sizes[2] / sizes[1]) if sizes[1] else None,
            "median_m234_rel_margin": float(np.median([v["m234_rel_margin"]
                                                       for v in cands.values()])),
            "median_dense_rel_margin": float(np.median([v["dense_rel_margin"]
                                                        for v in cands.values()])),
            "per_candidate": cands,
        }
    saturated = sum(1 for v in dense_scene.values() if v >= 1.0)
    return {"dense_scenes_at_ceiling": saturated, "n_scenes": len(dense_scene),
            "scenes": anatomy}


# ---------------------------------------------------------------- C. threshold transfer

def pair_scores(rows, method):
    """Unique per-(scene,pair) reference score and all opposed scores."""
    reference, opposed = {}, []
    for row in rows:
        score = row["scores"][method]
        key = (row["sequence"], tuple(row["pair"]))
        reference[key] = float(score["reference"])
        opposed.append((row["sequence"], float(score["opposed"])))
    return reference, opposed


def conformal_quantile(values, level=0.90):
    """Finite-sample one-sided split-conformal quantile."""
    values = np.sort(np.asarray(values, float))
    n = len(values)
    rank = int(np.ceil((n + 1) * level))
    return float(values[min(rank, n) - 1])


def coverage_at(reference, opposed, tau):
    ref = np.asarray(list(reference.values()), float)
    opp = np.asarray([v for _, v in opposed], float)
    return {"tau": tau,
            "reference_accept_rate": float(np.mean(ref <= tau)),
            "opposed_accept_rate": float(np.mean(opp <= tau)),
            "n_reference": len(ref), "n_opposed": len(opp)}


def split_control(reference, opposed, level, seed):
    """Within-dataset control: calibrate on half the scenes, test on the rest."""
    scenes = sorted({scene for scene, _ in reference})
    rng = np.random.RandomState(seed)
    rng.shuffle(scenes)
    half = set(scenes[: len(scenes) // 2])
    cal = [v for (scene, _), v in reference.items() if scene in half]
    test_ref = {k: v for k, v in reference.items() if k[0] not in half}
    test_opp = [(scene, v) for scene, v in opposed if scene not in half]
    tau = conformal_quantile(cal, level)
    out = coverage_at(test_ref, test_opp, tau)
    out["n_calibration"] = len(cal)
    return out


def threshold_transfer(tless_rows, tyol_rows, level=0.90):
    tless_ref, tless_opp = pair_scores(tless_rows, "dense_600")
    tyol_ref, tyol_opp = pair_scores(tyol_rows, "dense")
    tau_tless = conformal_quantile(list(tless_ref.values()), level)
    tau_tyol = conformal_quantile(list(tyol_ref.values()), level)
    return {
        "level": level,
        "scale_summary": {
            "tless_reference_median": float(np.median(list(tless_ref.values()))),
            "tyol_reference_median": float(np.median(list(tyol_ref.values()))),
            "tless_opposed_median": float(np.median([v for _, v in tless_opp])),
            "tyol_opposed_median": float(np.median([v for _, v in tyol_opp])),
        },
        "within_tless_control": split_control(tless_ref, tless_opp, level, SEED),
        "within_tyol_control": split_control(tyol_ref, tyol_opp, level, SEED + 1),
        "tless_to_tyol": coverage_at(tyol_ref, tyol_opp, tau_tless),
        "tyol_to_tless": coverage_at(tless_ref, tless_opp, tau_tyol),
    }


# ---------------------------------------------------------------- D. power curves

def power_lb_positive(population, n_scenes, rng, outer=POWER_OUTER, inner=POWER_INNER):
    """Power of `scene-bootstrap CI95 lower bound > 0` when drawing n_scenes."""
    population = np.asarray(population, float)
    hits = 0
    for _ in range(outer):
        sample = population[rng.randint(0, len(population), n_scenes)]
        idx = rng.randint(0, n_scenes, (inner, n_scenes))
        means = sample[idx].mean(axis=1)
        if np.quantile(means, 0.025) > 0:
            hits += 1
    return hits / outer


def design_power(tyol_rows, tless_rows):
    tyol = np.asarray(list(paired_sequence_delta(
        tyol_rows, "dense", "moment234", "rotation").values()))
    tless = np.asarray(list(paired_sequence_delta(
        tless_rows, "dense_600", "covariance_600", "rotation").values()))
    rng = np.random.RandomState(SEED)
    observed_mean = float(tyol.mean())
    nonzero = tyol[tyol != 0]
    curves = {}
    for target in POWER_GRID_DELTA:
        scaled = tyol * (target / observed_mean)  # keep the zero pattern, rescale magnitude
        curves[f"tyol_shape_delta_{target:.2f}"] = {
            str(n): power_lb_positive(scaled, n, rng) for n in POWER_GRID_N}
    curves["tless_shape_observed"] = {
        str(n): power_lb_positive(tless, n, rng) for n in POWER_GRID_N}
    return {"observed_tyol_mean": observed_mean,
            "observed_tyol_zero_fraction": float(np.mean(tyol == 0)),
            "observed_nonzero_mean": float(nonzero.mean()) if len(nonzero) else 0.0,
            "observed_tless_mean": float(tless.mean()),
            "criterion": "scene-bootstrap CI95 lower bound > 0",
            "outer_sims": POWER_OUTER, "inner_bootstrap": POWER_INNER,
            "curves": curves}


# ---------------------------------------------------------------- main

def main():
    root = Path(__file__).resolve().parents[1]
    tless = load(root / "results_20260720_tless_external.json")
    tyol = load(root / "results_20260720_tyol_external.json")
    models = load(root / "tyol_models_info.json")
    assert tless["schema"] == "tless_external_boundary_v1" or "rows" in tless
    assert tyol["schema"] == "tyol_external_replication_v1"

    result = {
        "schema": "local_sensitivity_v1",
        "status": "SENSITIVITY_ANALYSIS_ONLY",
        "seed": SEED,
        "bootstrap_repeats": REPEATS,
        "leave_two_largest_out": leave_two_largest_out(tyol["rows"]),
        "leave_k_largest_out": leave_k_largest_out(tyol["rows"]),
        "ceiling_anatomy": ceiling_anatomy(tyol["rows"], models),
        "threshold_transfer": threshold_transfer(tless["rows"], tyol["rows"]),
        "design_power": design_power(tyol["rows"], tless["rows"]),
    }
    out = root / "results_20260720_local_sensitivity.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    l2o = result["leave_two_largest_out"]
    print("A. leave-2-out: dropped", l2o["dropped_scenes"],
          "mean", round(l2o["bootstrap"]["mean"], 4),
          "ci95", [round(x, 4) for x in l2o["bootstrap"]["ci95"]],
          "sign p", round(l2o["directions"]["sign_test_one_sided_p"], 5))
    ca = result["ceiling_anatomy"]
    print("B. ceiling:", ca["dense_scenes_at_ceiling"], "/", ca["n_scenes"], "dense scenes at 1.0")
    for scene, entry in ca["scenes"].items():
        if entry["m234_scene_acc"] < 1.0:
            print("   m234 miss:", scene, "obj", entry["object_id"],
                  "acc", round(entry["m234_scene_acc"], 3),
                  "wrong", entry["m234_wrong_candidates"],
                  "aspect(mid/min, max/mid)",
                  (round(entry["aspect_mid_over_min"], 2),
                   round(entry["aspect_max_over_mid"], 2)))
    tt = result["threshold_transfer"]
    print("C. scale medians:", {k: round(v, 5) for k, v in tt["scale_summary"].items()})
    for key in ("within_tless_control", "within_tyol_control", "tless_to_tyol", "tyol_to_tless"):
        c = tt[key]
        print(f"   {key}: tau={c['tau']:.5f} ref_accept={c['reference_accept_rate']:.3f}"
              f" opp_accept={c['opposed_accept_rate']:.3f}")
    dp = result["design_power"]
    print("D. power (criterion:", dp["criterion"] + ")")
    for name, curve in dp["curves"].items():
        print("  ", name, {n: round(p, 2) for n, p in curve.items()})


if __name__ == "__main__":
    main()
