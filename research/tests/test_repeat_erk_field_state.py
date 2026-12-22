import numpy as np
import pandas as pd

from repeat_erk_field_state import shared_state, split_pulses


def test_block_retains_early_pulses_and_uses_ceiling():
    assert split_pulses([30, 60, 90]) == ([30, 60, 90], [])
    assert split_pulses([30, 60, 90, 120, 150]) == ([30, 60, 90], [120, 150])


def test_shared_shift_uses_only_available_tracks_and_never_crosses_fields():
    rows = pd.DataFrame(
        {
            "field": ["a", "a", "a", "b"],
            "minute": [30] * 4,
            "log_start": [5.0, 7.0, 50.0, 2.0],
            "pretrend": [0.0, 0.1, 0.2, -0.4],
        }
    )
    prior = pd.DataFrame(
        {
            "endpoint_effective_history": [1.0, 2.0, 0.0, 0.0],
            "past_log_endpoint": [2.0, 4.0, 0.0, 0.0],
            "weighted_response": [1.0, -1.0, 0.0, 0.0],
        }
    )
    x = shared_state(rows, prior)
    np.testing.assert_allclose(x.field_shift, [3.0, 3.0, 3.0, 0.0])
    np.testing.assert_allclose(x.individual_shift, [-1.0, 1.0, 0.0, 0.0])
    np.testing.assert_allclose(x.personal_coverage, [2 / 3, 2 / 3, 2 / 3, 0.0])
