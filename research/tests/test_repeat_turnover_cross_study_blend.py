import numpy as np
from repeat_turnover_cross_study_blend import optimal_pair, simplex_weights


def test_other_studies_have_equal_weight_despite_different_protein_counts():
    banks = [
        np.tile([0.0, 1.0], (100, 1)),
        np.tile([0.0, 1.0], (1, 1)),
        np.tile([0.0, 1.0], (1, 1)),
    ]
    ys = [np.ones(100), np.zeros(1), np.zeros(1)]
    assert optimal_pair(banks, ys) == 1
    w = simplex_weights(banks, ys)
    np.testing.assert_allclose(w, [1.0, 0.0], atol=1e-8)


def test_interior_blend_and_equal_forecasts():
    b = [np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])]
    y = [np.array([0.25, 0.75, 0.5])]
    np.testing.assert_allclose(optimal_pair(b, y), 0.25)
    assert optimal_pair([np.ones((2, 2))], [np.array([0.1, 0.4])]) == 0.5
