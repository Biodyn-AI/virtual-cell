import numpy as np
import pandas as pd

from repeat_native_growth_errors import field_reference, signed_errors


def test_fields_preserve_physical_well_and_clock_instead_of_crossing_sites():
    observed = pd.DataFrame(
        [["2020", "R", "B01", i, "medium", h, n]
         for i, h, n in [(1, 24, 1), (2, 24, 7), (1, 36, 3), (2, 36, 7)]],
        columns=["acquisition", "line", "physical_group", "field", "condition", "hour", "count"]
    )
    out = field_reference(observed[observed.hour.eq(24)], observed[observed.hour.eq(36)])
    assert out["medium"]["mean_absolute_field_difference_log2"] == 1
    assert out["medium"]["mean_absolute_field_difference_count36"] == 4


def test_signed_error_distinguishes_underprediction_from_average_absolute_loss():
    out = signed_errors(np.array([1.0, -1.0]), np.array([3.0, -3.0]))
    assert out == {"forecast_mean": 0.0, "signed_error": 0.0, "mae": 2.0}
