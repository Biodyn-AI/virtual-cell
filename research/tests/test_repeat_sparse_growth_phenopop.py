import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_sparse_growth_phenopop import intervals, native_curve


def rate(parameters, dose, time):
    a, b, e, n = parameters
    r = a + np.log(b + (1 - b) / (1 + (dose / e) ** n))
    return np.exp(np.outer(r, time))


def test_unknown_initial_number_cancels_in_three_successive_mixture_factors():
    d = np.array([0.0, 0.1, 0.5, 1.0, 3.0, 10.0])
    p = [0.24, 0.970, np.log(0.25), 0.995, np.log(3.0)]
    early, late = intervals(d, 0.025, p, 2, True, rate)
    mix = 0.24 * rate([0.025, 0.970, 0.25, 1], d, [24, 48, 72])
    mix += 0.76 * rate([0.025, 0.995, 3, 1], d, [24, 48, 72])
    np.testing.assert_allclose(early, mix[:, 1] / mix[:, 0])
    np.testing.assert_allclose(late, mix[:, 2] / mix[:, 1])
    reset_early, reset_late = intervals(d, 0.025, p, 2, False, rate)
    np.testing.assert_allclose(reset_early, mix[:, 0])
    np.testing.assert_allclose(reset_late, early)


def test_same_observed_native_curve_can_forecast_different_future_counts():
    d = np.array([0, 0.25, 1.0, 6])

    def params(p):
        return [
            p,
            np.log(0.6 / p) / 24,
            0.95,
            0.4,
            1,
            np.log(1.1 / (1 - p)) / 24,
            0.99,
            2.0,
            1,
            2,
            1,
        ]

    one = native_curve(d, params(0.25), 2, rate)
    two = native_curve(d, params(0.4), 2, rate)
    np.testing.assert_allclose(one[:, 0], two[:, 0], atol=1e-12)
    assert np.max(abs(one[:, 1] - two[:, 1])) > 0.07


def test_original_default_invocation_sets_no_inference_overrides():
    from repeat_sparse_growth_phenopop import native_options, names_for

    assert native_options(200) == {}
    assert native_options(32)["optimizer_options"]["options"]["maxiter"] == 1000
    assert len(set(names_for(8)) | set(names_for(32)) | set(names_for(200))) == 12
