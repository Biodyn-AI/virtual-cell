from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_hour_boundary_and_missing_measurements():
    from fate_transfer_cdk2 import hourly

    trace = [[0, .2, .4, np.nan, np.nan, 1, 1, np.nan, np.nan, np.nan]]
    assert hourly(trace)[0, 0] == pytest.approx(.2)
    assert np.isnan(hourly(trace)[0, 1])


def test_transition_clock_duration_and_normalization():
    from fate_transfer_cdk2 import labels, transition

    observations = np.tile(np.array([.3,.3,1.5,1.5,.3,.3,1.5,1.5]), (50, 1))
    states, ages = labels(observations, 4)
    assert ages[0].tolist() == [0,1,0,1,0,1,0,1]
    matrix = transition(states, ages, 4)
    assert np.allclose(matrix.sum(1), 1)
    assert matrix[0,1] > .95
    assert matrix[1,8] > .95


def test_prefix_view_physically_excludes_future_columns():
    from fate_transfer_cdk2 import lo_array

    class Panel:
        def iter_rows(self, *, min_row, max_row, min_col, max_col, values_only):
            assert min_row == 5 and min_col == 2 and max_col == 101
            return [[1.] * 100]
    assert lo_array(Panel(), 100).shape == (1, 100)


def test_direct_model_training_ends_within_its_input():
    from fate_transfer_cdk2 import examples

    data = np.ones((1,20)) * 1.5
    data[:,-1] = .2
    x, y = examples(data, 12)
    assert len(x) == 6 and y.tolist() == [0,0,0,0,0,1]


def test_new_trace_forecast_matches_original_locked_probabilities():
    from fate_transfer_predict import predict
    from fate_transfer_cdk2 import labels, transition

    trace = np.array([.4,.4,1.,1.4,1.5,1.4])
    states, ages = labels(np.tile(trace,(5,1)), 4)
    law = transition(states, ages, 4)
    supplied = {"MM": law.tolist()}
    actual = predict(supplied, "MM", trace[-4:], (2,))
    origin = states[0,-1]*4 + ages[0,-1]
    assert actual["probability_low"][0] == pytest.approx((law@law)[origin,:4].sum())
    with pytest.raises(ValueError):
        predict(supplied, "MM", [.4, np.nan, .8, .9], (2,))
