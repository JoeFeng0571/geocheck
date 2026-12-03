from pathlib import Path

from build_boundary_map import build


ROOT = Path(__file__).resolve().parents[1]


def test_frozen_boundary_map_has_disjoint_795_rollout_population():
    result = build(
        ROOT / "code_release/analyze_v3_strong_heuristic_results.json",
        ROOT / "code_release/analyze_v3_deployable_real_results.json",
        ROOT / "code_release/analyze_v3_selfcam_conformal_results.json",
    )
    assert result["natural_rollout_population"] == 795
    assert result["natural_visible_support"]["population"] == 411
    assert result["natural_opaque_containment"]["population"] == 384
    assert result["natural_opaque_containment"]["joint_minus_surface"]["ci95"][1] < 0
