import numpy as np

from itodd_deprivileged_core import (
    mask_variants,
    quantile_adjacent_pairs,
    score_pair,
    select_automatic_proposal,
    tie_correct,
)


def test_quantile_pairs_are_deterministic_and_unique():
    pairs = quantile_adjacent_pairs([9, 1, 3, 5, 7, 11])
    assert pairs == [(3, 5), (5, 7), (7, 9), (9, 11)]


def test_proposal_selection_uses_quality_then_center_without_gt():
    first = np.zeros((100, 100), bool); first[30:60, 30:60] = True
    second = np.zeros((100, 100), bool); second[40:70, 40:70] = True
    proposals = [
        {"segmentation": first, "predicted_iou": 0.8, "stability_score": 0.9},
        {"segmentation": second, "predicted_iou": 0.9, "stability_score": 0.7},
    ]
    selected, record = select_automatic_proposal(proposals, (100, 100))
    assert np.array_equal(selected, second)
    assert record["proposal_index"] == 1


def test_mask_variants_are_nested():
    mask = np.zeros((50, 50), bool); mask[10:40, 10:40] = True
    variants = mask_variants(mask)
    assert variants["erode7"].sum() < variants["erode3"].sum() < variants["raw"].sum()
    assert variants["raw"].sum() < variants["dilate3"].sum() < variants["dilate7"].sum()


def test_centered_rotation_is_centroid_tie_and_dense_can_resolve():
    rng = np.random.RandomState(5)
    source = rng.normal(size=(500, 3)) * [2.0, 1.0, 0.4]
    rows = score_pair(source, source)
    assert all(tie_correct(row["correct"]["centroid"], row["wrong"]["centroid"]) == 0.5
               for row in rows)
    assert all(tie_correct(row["correct"]["dense"], row["wrong"]["dense"]) == 1.0
               for row in rows)
    assert all(tie_correct(row["correct"]["candidate_refit"],
                           row["wrong"]["candidate_refit"]) == 0.5 for row in rows)
