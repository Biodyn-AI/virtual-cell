import numpy as np

from repeat_rna_power_clock import fit_power_clock, transformed_hours
from repeat_rna_three_clock import posterior_forecast


def test_fits_a_known_convex_decay_clock_from_two_changes():
    rate = np.linspace(.035, .28, 80)
    exposure = np.array([0., *transformed_hours(2., 4., 8., 1.65)[:2]])
    depth = np.full((len(rate), 3), 10_000_000)
    positive = np.rint(.55 * depth * np.exp(-1.4 * rate[:, None] * exposure))
    scale, power, _ = fit_power_clock(np.stack((positive, depth), axis=-1), rate, 2., 4.)
    np.testing.assert_allclose([scale, power], [1.4, 1.65], rtol=2e-6)


def test_unit_power_has_exact_exponential_limit():
    rate = np.array([.15, .31])
    counts = np.array([[[40, 80], [30, 80], [20, 80]], [[30, 40], [20, 40], [10, 40]]])
    t1, t2, future = transformed_hours(2., 4., 8., 1.)
    a = posterior_forecast(counts, rate, t1, 1., np.inf, .35, 640, second_hour=t2, target_hour=future)
    b = posterior_forecast(counts, rate, 2., 1., np.inf, .35, 640)
    np.testing.assert_array_equal(a["median"], b["median"])
