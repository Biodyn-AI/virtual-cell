import numpy as np
from scripts.repeat_turnover_data import anchor_for, gene_name, old_ratio, merge_dishes


def test_repeated_group_and_fraction_conversion():
    assert gene_name("a;A") == "A"
    assert gene_name("A;B") == ""
    assert anchor_for("A") == anchor_for("A")
    assert old_ratio(0) == 1 and old_ratio(3) == 0.25
    assert np.isnan(old_ratio(-1))
    first = np.array([0.75, np.nan, 0.8, np.nan])
    assert merge_dishes(first, [0.75, 0.5, np.nan, np.nan])
    np.testing.assert_allclose(first, [0.75, 0.5, 0.8, np.nan], equal_nan=True)
    assert not merge_dishes(first, [0.3, 0.5, np.nan, np.nan])
