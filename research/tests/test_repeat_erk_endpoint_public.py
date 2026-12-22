import numpy as np
import pandas as pd
import pytest
from repeat_erk_endpoint_public import append_endpoint_inputs


def test_competitors_receive_the_exact_candidate_anchor_and_endpoint_history():
    a = pd.DataFrame(
        {
            "id": ["aa", "bb"],
            "field": ["f", "f"],
            "track": [1, 1],
            "baseline": [16.0, 32.0],
            "relative_level": [1.0, 1.0],
            "minute": [0, 40],
            "response": [1.0, 0.0],
            "role": ["calibration", "calibration"],
        }
    )
    b = a.iloc[[0]].copy()
    b["id"], b["minute"], b["role"], b["response"] = "held", 80, "held", np.nan
    inputs, future, anchor, next_anchor = append_endpoint_inputs(
        a, b, np.ones((2, 1)), np.ones((1, 1))
    )
    np.testing.assert_array_equal(anchor, inputs[:, -1])
    np.testing.assert_array_equal(next_anchor, future[:, -1])
    assert inputs[0, -1] == 0
    assert inputs[1, -1] > 1
    assert future.shape == (1, 6)
    b["response"] = 3.0
    with pytest.raises(ValueError, match="masked"):
        append_endpoint_inputs(a, b, np.ones((2, 1)), np.ones((1, 1)))
