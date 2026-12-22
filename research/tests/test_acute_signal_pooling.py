import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_pooling_preserves_each_condition_intercept_and_equal_response_signals():
    from acute_signal_pooling import surfaces

    x = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([[1.0, 5.0], [2.0, 6.0], [3.0, 7.0], [4.0, 8.0]])
    for _, prediction in surfaces(x, y, [[1.5]]).items():
        np.testing.assert_allclose(prediction, [[2.5, 6.5]])


def test_model_choice_is_fitted_without_receiving_outcomes():
    from acute_signal_pooling import fit_omission

    x = np.arange(18).reshape(9, 2).astype(float)
    train = np.column_stack((x[:, 0] + 2, x[:, 0] + 3))
    inputs = {"basal": x[:, :1], "receptor": x, "all_basal": np.column_stack((x, x**2))}
    first = fit_omission(inputs, train, 8, list(range(8)))
    train[8] = [-500, 100]
    second = fit_omission(inputs, train, 8, list(range(8)))
    assert first == second
