import numpy as np
from repeat_native_growth_components import clustered_difference


def test_repeated_dates_stay_together_and_unequal_dates_keep_well_weight():
    output = clustered_difference(np.array([1.0, 3.0, -2.0]), np.array(["A", "A", "B"]))
    assert output["mean_change_when_removed"] == 2 / 3
    assert output["draws"] == [2.0, 2 / 3, 2 / 3, -2.0]
    assert output["adjusted_lower"] == -2
