import pytest

from safety_power import clopper_pearson_upper, zero_event_table


def test_zero_event_bound_matches_closed_form():
    # For zero events, the exact one-sided upper bound is 1 - alpha^(1/n).
    expected = 1.0 - 0.05 ** (1.0 / 20)
    assert clopper_pearson_upper(0, 20) == pytest.approx(expected)


def test_more_independent_clusters_tighten_bound():
    values = [row["zero_event_one_sided_upper"] for row in zero_event_table()]
    assert values == sorted(values, reverse=True)
    assert values[0] > 0.10
    assert values[-1] < 0.01


def test_invalid_counts_fail_closed():
    with pytest.raises(ValueError):
        clopper_pearson_upper(1, 0)
    with pytest.raises(ValueError):
        clopper_pearson_upper(3, 2)
