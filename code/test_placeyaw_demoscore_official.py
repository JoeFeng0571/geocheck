import json

import numpy as np

from placeyaw_demoscore_official import (
    EXPECTED_COMMIT,
    EXPECTED_MODELS_SHA256,
    analyze,
    fixed_trajectory,
    frozen_hashes,
    validate_online_artifact,
)


def test_fixed_trajectory_truncates_and_repeats_last_action():
    short = np.array([[1.0, 2.0], [3.0, 4.0]], np.float32)
    result = fixed_trajectory(short, steps=4)
    assert result.tolist() == [[1.0, 2.0], [3.0, 4.0], [3.0, 4.0], [3.0, 4.0]]
    assert fixed_trajectory(np.arange(10)[:, None], steps=3).ravel().tolist() == [0, 1, 2]


def test_paired_analysis_uses_matching_sixteen_seeds(tmp_path):
    hashes = frozen_hashes()
    evaluation = {"schema": "placeyaw_demoscore_official_v1", **hashes,
                  "official_commit": EXPECTED_COMMIT,
                  "official_models_sha256": EXPECTED_MODELS_SHA256,
                  "policy_seeds": list(range(1, 17)), "n_eval": 30,
                  "online_rollouts": 200,
                  "demoscore_all": [0.4] * 16, "selection_purity": 0.8,
                  "online_successes": 100, "online_failures": 100,
                  "classifier_folds": []}
    first = {"seeds": list(range(1, 9)), "cert_all": [0.6] * 8}
    second = {"seeds": list(range(9, 17)), "cert_all": [0.6] * 8}
    paths = [tmp_path / name for name in ("eval.json", "first.json", "second.json", "out.json")]
    for path, payload in zip(paths[:3], (evaluation, first, second)):
        path.write_text(json.dumps(payload), encoding="utf-8")
    result = analyze(paths[0], paths[1], paths[2], paths[3])
    assert result["verdict"] == "geocheck_superiority"
    assert abs(result["delta_mean"] - 0.2) < 1e-12


def test_online_artifact_rejects_replaced_seed():
    groups = np.repeat(np.arange(4), 50)
    seeds = np.concatenate([910000 + 1000 * group + np.arange(50) for group in range(4)])
    payload = {"schema": np.asarray("placeyaw_demoscore_online_v1"),
               "trajectories": np.zeros((200, 200, 7), np.float32),
               "labels": np.zeros(200, np.int8), "groups": groups,
               "seeds": seeds, "checkpoints": np.asarray([25, 75, 150, 300])}
    validate_online_artifact(payload)
    payload["seeds"] = seeds.copy(); payload["seeds"][-1] += 1
    try:
        validate_online_artifact(payload)
    except RuntimeError as error:
        assert "seeds" in str(error)
    else:
        raise AssertionError("replaced online seed accepted")
