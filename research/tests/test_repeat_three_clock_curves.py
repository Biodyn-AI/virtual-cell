import numpy as np
from repeat_three_clock_curves import interval_models, issue


def test_exact_logistic_uses_two_observed_odds_ratios_at_fixed_capacity():
    x = np.array([[19.0, 39.0]])
    models = interval_models(x)
    # Pseudocounts 20 -> 40, K=80, odds 1/3 -> 1 -> 3; next count is 59.
    np.testing.assert_allclose(models["exact_logistic_2"], [59.0])
    np.testing.assert_allclose(
        interval_models(np.array([[6.0, 6.0]]))["exact_gompertz_2"], [6.0]
    )
    result = issue(
        np.array([[5.0, 8.0, 12.0], [9.0, 6.0, 3.0], [20.0, 24.0, 30.0]]),
        np.array(["d1", "d1", "d2"]),
    )
    assert all(np.isfinite(v).all() for v in result.values())
