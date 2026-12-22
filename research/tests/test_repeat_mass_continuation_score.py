import numpy as np
import pandas as pd
from repeat_mass_continuation_score import date_errors


def test_unequal_number_of_cells_cannot_overweight_a_well_or_drug():
    p = pd.DataFrame(
        {
            "date": ["d"] * 5,
            "well": ["A", "A", "A", "B", "C"],
            "drug": ["x", "x", "x", "x", "y"],
        }
    )
    days, mean = date_errors(p, np.array([[1.0], [1.0], [1.0], [3.0], [6.0]]))
    assert days == ["d"]
    np.testing.assert_equal(mean, [[4.0]])
