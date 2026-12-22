import numpy as np
from vhcell.shared_reference_policy import fit_weight, loss_curve, mix_forecasts


def test_zero_error_reference_recovers_fallback_with_shrinkage():
    model = np.array([[4.0, 4.0], [4.0, 4.0]])
    fallback = np.zeros_like(model)
    y = np.array([[0.0, np.nan], [0.0, 0.0]])
    risk = loss_curve(model, fallback, y, ["a", "b"])
    assert fit_weight(risk) == 0.4
    np.testing.assert_array_equal(
        mix_forecasts(model, fallback, 0.25), np.ones_like(model)
    )


def test_root_is_single_vote_and_uninformative_reference_ties_stay_neutral():
    x = np.arange(4.0)[:, None]
    y = x + 1
    risk = loss_curve(x, x, y, ["a", "a", "a", "b"])
    assert risk.shape == (2, 101) and fit_weight(risk) == 0.5


def test_exact_half_percentage_uses_even_rounding():
    curve = np.tile((np.arange(101) - 35) ** 2, (8, 1))
    assert fit_weight(curve) == 0.42
