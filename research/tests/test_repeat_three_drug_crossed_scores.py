import numpy as np

from scripts.repeat_three_drug_crossed_scores import compare


def test_repeated_donor_orders_and_fixed_rival():
    # The same two donors must remain intact when resampling three drug pairs.
    predictions = np.array([[[0.0, 0.5], [1.0, 0.5], [1.0, 0.5]]] * 2)
    outcomes = np.array([[2.0, 1.0, 3.0]] * 2)
    observed = compare(predictions, outcomes, 0, 31, 100)
    np.testing.assert_array_equal(observed["brier"], [0.0, 0.25])
    np.testing.assert_array_equal(observed["strongest_gain_95"], [0.25, 0.25])


def test_incomplete_receiving_donor_fails():
    import pytest
    with pytest.raises(ValueError):
        compare(np.ones((1, 3, 2)) * .5, np.array([[2., np.nan, 3.]]), 0, 1, 4)
