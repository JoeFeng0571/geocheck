import json

import numpy as np

import run_itodd_deprivileged as runner
from run_itodd_deprivileged import analyze, assert_quality_schema, frozen_data_hashes


def synthetic_payload(backbone="vggt", scenes=12):
    rows = []
    for scene in range(scenes):
        for variant in ("raw", "erode3", "erode7", "dilate3", "dilate7"):
            comparisons = []
            for _ in range(6):
                comparisons.append({"correct": {"candidate_refit": 1.0, "centroid": 0.0,
                                                  "moment234": 0.0, "dense": 0.0},
                                    "wrong": {"candidate_refit": 1.0, "centroid": 0.0,
                                              "moment234": 0.0, "dense": 1.0}})
            rows.append({"scene_id": str(scene), "pair_id": str(scene), "variant": variant,
                         "support": [500, 500], "comparisons": comparisons})
    return {"schema": "itodd_deprivileged_scores_v1", "backbone": backbone,
            **frozen_data_hashes(),
            "scene_count": scenes, "quality_pair_count": scenes,
            "coverage": {name: scenes for name in ("raw", "erode3", "erode7", "dilate3", "dilate7")},
            "rows": rows}


def test_quality_schema_rejects_outcome_keys():
    try:
        assert_quality_schema({"candidate_count": 3})
    except RuntimeError:
        pass
    else:
        raise AssertionError("outcome-bearing quality key accepted")


def test_sam2_preflight_rejects_modified_source(tmp_path, monkeypatch):
    repo = tmp_path / "sam2"
    config = repo / runner.EXPECTED_SAM2_CONFIG
    config.parent.mkdir(parents=True); config.write_text("model: frozen\n", encoding="utf-8")
    checkpoint = tmp_path / "sam.pt"; checkpoint.write_bytes(b"frozen-checkpoint")
    monkeypatch.setattr(runner, "EXPECTED_SAM2_CHECKPOINT_BYTES", checkpoint.stat().st_size)
    monkeypatch.setattr(runner, "EXPECTED_SAM2_CHECKPOINT_SHA256", runner.sha256(checkpoint))

    def clean(command, text):
        return runner.EXPECTED_SAM2_COMMIT + "\n" if "rev-parse" in command else ""

    monkeypatch.setattr(runner.subprocess, "check_output", clean)
    runner.verify_sam2(repo, checkpoint)

    def modified(command, text):
        return runner.EXPECTED_SAM2_COMMIT + "\n" if "rev-parse" in command else " M sam2/model.py\n"

    monkeypatch.setattr(runner.subprocess, "check_output", modified)
    try:
        runner.verify_sam2(repo, checkpoint)
    except RuntimeError as error:
        assert "modified" in str(error)
    else:
        raise AssertionError("modified SAM2 source accepted")


def test_analysis_gates_pass_only_declared_hierarchy(tmp_path):
    payload = synthetic_payload()
    score_path, output_path = tmp_path / "scores.json", tmp_path / "analysis.json"
    score_path.write_text(json.dumps(payload), encoding="utf-8")
    result = analyze(score_path, output_path)
    assert result["gates"] == {"premise": True, "mechanism": True,
                               "strong_baseline": True, "mask_robustness": True}
    assert result["confirmatory_status"] == "pass"
    loaded = json.loads(output_path.read_text(encoding="utf-8"))
    assert loaded["metrics"]["raw"]["candidate_refit"]["estimate"] == 0.5


def test_analysis_keeps_negative_strong_baseline_binding(tmp_path):
    payload = synthetic_payload()
    for row in payload["rows"]:
        for item in row["comparisons"]:
            item["wrong"]["moment234"] = 2.0
    score_path, output_path = tmp_path / "scores.json", tmp_path / "analysis.json"
    score_path.write_text(json.dumps(payload), encoding="utf-8")
    result = analyze(score_path, output_path)
    assert result["gates"]["mechanism"]
    assert not result["gates"]["strong_baseline"]
    assert result["confirmatory_status"] == "fail"


def test_analysis_reports_unmet_premise_without_method_verdict(tmp_path):
    payload = synthetic_payload(scenes=7)
    score_path, output_path = tmp_path / "scores.json", tmp_path / "analysis.json"
    score_path.write_text(json.dumps(payload), encoding="utf-8")
    result = analyze(score_path, output_path)
    assert result["confirmatory_status"] == "premise_not_met"
    assert not result["gates"]["premise"]


def test_analysis_reports_zero_coverage_as_unmet_premise(tmp_path):
    payload = synthetic_payload(scenes=0)
    payload["scene_count"] = 1
    score_path, output_path = tmp_path / "scores.json", tmp_path / "analysis.json"
    score_path.write_text(json.dumps(payload), encoding="utf-8")
    result = analyze(score_path, output_path)
    assert result["confirmatory_status"] == "premise_not_met"
    assert result["coverage"]["raw"] == 0
    assert result["gates"]["mask_robustness"] is False


def test_analysis_rejects_non_vggt_primary(tmp_path):
    payload = synthetic_payload(backbone="pi3")
    score_path, output_path = tmp_path / "scores.json", tmp_path / "analysis.json"
    score_path.write_text(json.dumps(payload), encoding="utf-8")
    try:
        analyze(score_path, output_path)
    except RuntimeError as error:
        assert "VGGT" in str(error)
    else:
        raise AssertionError("Pi3 artifact accepted as confirmatory primary")


def test_pi3_replication_requires_pi3_artifact(tmp_path):
    primary, wrong_replication = synthetic_payload(), synthetic_payload(backbone="vggt")
    paths = [tmp_path / name for name in ("primary.json", "replication.json", "analysis.json")]
    paths[0].write_text(json.dumps(primary), encoding="utf-8")
    paths[1].write_text(json.dumps(wrong_replication), encoding="utf-8")
    try:
        analyze(paths[0], paths[2], paths[1])
    except RuntimeError as error:
        assert "Pi3" in str(error)
    else:
        raise AssertionError("non-Pi3 artifact accepted as replication")
