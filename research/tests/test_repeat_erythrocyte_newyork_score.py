import numpy as np
from repeat_erythrocyte_newyork_score import compare


def test_paired_frozen_aliases_and_distinct_rival_remain_in_universe():
    y = np.array([[5.0, 9.0], [8.0, 2.0]])
    forecasts = np.stack([y, y, y + np.array([[2.0, 2.0], [3.0, 3.0]])])
    q = compare(y, forecasts, ["n", "same_without_partition", "constant"], "n")
    assert q["all"]["gain"] == 0
    assert q["distinct"]["gain"] == 2.5
    assert q["rank"] == 1
    assert q["aliases"] == ["same_without_partition"]
