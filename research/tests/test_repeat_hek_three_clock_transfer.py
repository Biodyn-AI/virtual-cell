import numpy as np

from repeat_hek_replicate_slopes import resampled_moments, slope_moments


def test_adjustment_refits_external_rate_in_chromosome_draws():
    rng = np.random.default_rng(42)
    chromosome = np.repeat(np.arange(6), 13)
    rate = rng.uniform(.03, .4, len(chromosome))
    levels = rng.normal(size=(len(rate), 9))
    loadings = np.linspace(-7, 9, 9)
    shifted = levels + rate[:, None] * loadings
    expected = resampled_moments(levels, chromosome, draws=96, adjust_for=rate)
    actual = resampled_moments(shifted, chromosome, draws=96, adjust_for=rate)
    # Explicit gene-level regression gives an independent point-estimate oracle.
    design = np.column_stack([np.ones(len(rate)), rate])
    residuals = shifted - design @ np.linalg.lstsq(design, shifted, rcond=None)[0]
    oracle = slope_moments(np.cov(residuals, rowvar=False))
    for metric in ('disjoint_middle_covariance', 'shared_middle_correlation', 'early_reliability'):
        np.testing.assert_allclose(actual[metric]['estimate'], oracle[metric], atol=1e-12)
        np.testing.assert_allclose(actual[metric]['interval'], expected[metric]['interval'], atol=1e-12)


def test_three_clock_fallback_and_middle_omission():
    from repeat_hek_three_clock_transfer import three_clock_forecasts

    rate = np.linspace(.035, .16, 44)
    fraction = .18 * np.exp(-rate[:, None] * np.array([0, 2, 4]))
    total = np.full(fraction.shape, 2000)
    counts = np.stack([np.rint(total*fraction).astype(int), total], axis=-1)
    # Label and depth are both zero when the last assay measurement is missing.
    counts[0, 2] = 0
    folded = np.repeat([0, 1], 22)
    field, fits = three_clock_forecasts(counts, rate, np.full(len(rate), 2), folded)
    fallback = (counts[0, 1, 0]+.5)/(counts[0, 1, 1]+1)*np.exp(-6*rate[0])
    for values in field.values():
        np.testing.assert_allclose(values[0], fallback)
        assert np.isfinite(values).all() and np.all((values >= 0) & (values <= 1))
    # Changes in a query row can affect its full likelihood, never its fold's fitted
    # calibration parameters or its own middle-omission posterior.
    varied = counts.copy()
    varied[4, 1, 0] //= 3
    other, other_fits = three_clock_forecasts(varied, rate, np.full(len(rate), 2), folded)
    assert fits['0'] == other_fits['0']
    assert field['omit_middle'][4] == other['omit_middle'][4]
    assert field['delayed'][4] != other['delayed'][4]
