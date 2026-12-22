import numpy as np

from scripts.organoid_gene_shrinkage import fit_slopes, select_prior


def test_centered_gene_slopes_include_global_and_ignore_missing_or_flat_features():
    variation = np.broadcast_to(np.arange(6.0)[:, None], (6, 4)).copy()
    variation[:, 1] = 4
    residual = 19 + 1.6 * variation
    residual[:4, 2] = np.nan
    residual[:, 3] = 50 - variation[:, 3]
    assert np.array_equal(fit_slopes(variation, residual, 1., 0.), np.ones(4))
    weights = fit_slopes(variation, residual, 1., 10.)
    assert 1.59 < weights[0] <= 1.6
    assert np.array_equal(weights[1:], [1., 1., 0.])


def test_select_prior_on_noiseless_or_uninformative_donors():
    x = np.arange(-3, 4, dtype=float)[:, None]
    anchor = np.zeros_like(x)
    prior, losses = select_prior(2*x, anchor, x, 1.)
    assert prior > 0 and losses[-1] < losses[0]
    prior, losses = select_prior(x, anchor, x, 1.)
    assert prior == 0 and np.allclose(losses, 0)
