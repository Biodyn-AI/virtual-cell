import numpy as np
from scipy.integrate import solve_ivp

from repeat_rna_splicing_model import chase, rate_forecast


def test_precursor_flux_matches_direct_integration_including_equal_rates():
    for b, g in ((0.5, 0.5), (0.2, 1.3), (2.0, 0.1)):
        initial = [0.85, 0.65]
        obs = solve_ivp(
            lambda t, y: [-b * y[0], g * (y[0] - y[1])],
            (0, 4),
            initial,
            rtol=1e-11,
            atol=1e-13,
        )
        np.testing.assert_allclose(
            chase(0.85, 0.65, b, g, 4)[1], obs.y[1, -1], atol=1e-10
        )
        np.testing.assert_allclose(
            chase(0.85, 0.65, b, g, 4, coupled=False)[1], 0.65 * np.exp(-4 * g)
        )


def test_no_precursor_counts_still_yields_a_finite_held_gene_forecast():
    counts = np.array([[80, 20, 0, 0, 40, 60, 0, 0], [40, 60, 8, 2, 20, 80, 2, 8]])
    v = rate_forecast(counts, 20, 1, True)
    assert v.shape == (2,) and np.all((0 <= v) & (v <= 1))


def test_rate_posterior_batches_preserve_gene_order_and_exact_forecasts():
    rng = np.random.default_rng(42)
    counts = rng.integers(0, 120, (803, 8))
    whole = rate_forecast(counts, 80, 2, True)
    np.testing.assert_array_equal(
        whole,
        np.concatenate(
            [rate_forecast(x, 80, 2, True) for x in np.array_split(counts, 9)]
        ),
    )
