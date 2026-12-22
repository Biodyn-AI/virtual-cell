import numpy as np
import pandas as pd

from repeat_erk_pulse_benchmarks import calibrated_reference, compact_context


def test_context_is_deterministic_balanced_and_independent_of_outcomes():
    rows = pd.DataFrame(
        {
            "id": [f"i{k}" for k in range(10)],
            "site": ["A"] * 8 + ["B"] * 2,
            "acquisition": ["x"] * 8 + ["y"] * 2,
            "field": ["f"] * 8 + ["g"] * 2,
            "minute": [1] * 8 + [2] * 2,
            "response": np.arange(10.0),
        }
    )
    a = compact_context(rows, 4)
    b = compact_context(rows.assign(response=-rows.response), 4)
    np.testing.assert_array_equal(a, b)
    assert len(set(a)) == 4
    assert set(rows.site.iloc[a]) == {"A", "B"}


def test_a_missing_exact_schedule_falls_back_to_the_historical_site():
    tr = pd.DataFrame(
        {
            "site": ["x", "x", "y"],
            "condition": ["a", "a", "b"],
            "response": [0.1, 0.3, 1.0],
        }
    )
    q = pd.DataFrame({"site": ["x", "y", "new"], "condition": ["b", "b", "a"]})
    np.testing.assert_allclose(
        calibrated_reference(tr, q, ["site", "condition"]), [0.2, 1.0, 0.3]
    )
