"""Scene-cluster bootstrap for the Pi3 counterfactual free-space gate."""
import argparse
import json

import numpy as np


def auc(negative, positive):
    negative, positive = np.asarray(negative, float), np.asarray(positive, float)
    difference = positive[:, None] - negative[None, :]
    return float((np.count_nonzero(difference > 0) +
                  0.5 * np.count_nonzero(difference == 0)) / difference.size)


def paired_win(negative, positive):
    negative, positive = np.asarray(negative, float), np.asarray(positive, float)
    return float(np.mean(positive > negative) + 0.5 * np.mean(positive == negative))


def evaluate(raw, kind, dose, index):
    return {
        metric: {
            "auroc": auc(np.asarray(raw["true"][metric])[index],
                         np.asarray(raw[kind][dose][metric])[index]),
            "paired_win": paired_win(np.asarray(raw["true"][metric])[index],
                                     np.asarray(raw[kind][dose][metric])[index]),
        }
        for metric in ("surface", "free", "combined")
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--output", default="analyze_v3_freespace_bootstrap_results.json")
    parser.add_argument("--repeats", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260718)
    args = parser.parse_args()
    data = json.load(open(args.input, encoding="utf-8"))
    raw = data["raw_main"]
    scene_ids = np.asarray(raw["scene_ids"], int)
    scenes = np.unique(scene_ids)
    by_scene = {scene: np.where(scene_ids == scene)[0] for scene in scenes}
    rng = np.random.RandomState(args.seed)
    output = {
        "protocol": {"unit": "scene", "repeats": args.repeats,
                     "profile": data["main_profile"]},
        "translation": {}, "rotation": {},
    }
    full_index = np.arange(len(scene_ids))
    for kind in ("translation", "rotation"):
        for dose in raw[kind]:
            point = evaluate(raw, kind, dose, full_index)
            auc_delta, paired_delta = [], []
            for _ in range(args.repeats):
                sampled = rng.choice(scenes, size=len(scenes), replace=True)
                index = np.concatenate([by_scene[scene] for scene in sampled])
                values = evaluate(raw, kind, dose, index)
                auc_delta.append(values["combined"]["auroc"] - values["surface"]["auroc"])
                paired_delta.append(
                    values["combined"]["paired_win"] - values["surface"]["paired_win"])
            output[kind][dose] = {
                "point": point,
                "combined_minus_surface_auroc": {
                    "point": point["combined"]["auroc"] - point["surface"]["auroc"],
                    "ci95": np.quantile(auc_delta, [0.025, 0.975]).tolist(),
                    "probability_le_zero": float(np.mean(np.asarray(auc_delta) <= 0.0)),
                },
                "combined_minus_surface_paired_win": {
                    "point": point["combined"]["paired_win"] - point["surface"]["paired_win"],
                    "ci95": np.quantile(paired_delta, [0.025, 0.975]).tolist(),
                    "probability_le_zero": float(np.mean(np.asarray(paired_delta) <= 0.0)),
                },
            }
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
    for kind in ("translation", "rotation"):
        print(kind)
        for dose, values in output[kind].items():
            delta = values["combined_minus_surface_auroc"]
            print(f"  {dose}: delta {delta['point']:+.3f}, "
                  f"cluster95 [{delta['ci95'][0]:+.3f}, {delta['ci95'][1]:+.3f}], "
                  f"P<=0 {delta['probability_le_zero']:.3f}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
