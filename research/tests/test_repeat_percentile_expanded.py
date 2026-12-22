"""Confirm feature membership, study isolation and independent optimality checks."""
import numpy as np
import pytest

from scripts.repeat_percentile_expanded import NAMES, fit


def test_receiving_loss_must_be_irrelevant_and_ablations_exact():
    rng = np.random.default_rng(42)
    matrices = rng.normal(size=(6, 90, 68))
    gram = {i: v.T @ v/90 for i, v in enumerate(matrices)}
    params = fit(gram, 1, NAMES)
    gram[1][:] = np.nan
    missing = fit(gram, 1, NAMES)
    for k, v in params.items():
        np.testing.assert_array_equal(missing[k], v)
        assert v.sum() == pytest.approx(1)
    def active(k):
        return {name for name, value in zip(NAMES, params[k]) if value}
    assert len(active('expanded')) == 68
    assert active('pair_only') == {'cohort_tabicl_centered', 'site_rank'}
    assert set(NAMES)-active('no_pooled_public') == {'cohort_tabicl', 'cohort_tabicl_centered'}
    assert set(NAMES)-active('no_adaptation') == {'context64', 'context96', 'site_rank', 'site_count'}
    with pytest.raises(ValueError):
        fit(gram, 1, NAMES[::-1])


def test_pair_matches_scalar_minimum_and_studies_have_equal_weight():
    rng = np.random.default_rng(79)
    residual = rng.normal(size=(6, 28, len(NAMES)))
    gram = {i: x.T @ x/len(x) for i, x in enumerate(residual)}
    a, b = [NAMES.index(k) for k in ('cohort_tabicl_centered', 'site_rank')]
    x, y = residual[1:, :, a], residual[1:, :, b]
    expected = (np.mean((y-x)*y)+1.e-6)/(np.mean((y-x)**2)+2.e-6)
    assert fit(gram, 0, NAMES)['pair_only'][a] == pytest.approx(expected)
