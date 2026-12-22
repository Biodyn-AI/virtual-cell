import numpy as np
import pytest

from scripts.repeat_surface_confirmation import fitted, resample, STUDY_ALPHA


def test_fitted_cdf_order_and_bounds():
    rng = np.random.default_rng(42)
    raw = np.sort(rng.random((3, 4, 7, 64)), axis=-1)
    names = ['kumo', 'multi', 'marginal']
    weights = {'methods': names, 'base': {'simplex': [.25, .75, 0.]}, 'residual': {}}
    spec = {'required': names, 'weights': {'kumo': 0.}, 'proposal': 'toy'}
    query = np.ones((4, 20))
    actual = fitted(names, raw, query, weights, spec)
    np.testing.assert_allclose(actual['simplex'], .25 * raw[0] + .75 * raw[1], atol=1e-7)
    np.testing.assert_allclose(actual['toy'], .5 * (raw[0] + raw[1]), atol=1e-7)
    with pytest.raises(ValueError):
        fitted(names[::-1], raw, query, weights, spec)


def test_paired_gain_with_reselection_and_repeated_search():
    scores = np.array([[.5, 1.5, .25], [1.5, .5, .25]])
    report = resample(scores, ['x', 'y', 'test'], draws=4096, detailed=True)
    assert report['rank'] == 1
    assert report['gain'] == .75
    assert report['interval95'] == [.25, .75]
    assert report['interval97_5'] == [.25, .75]
    assert report['serial_alpha'] == STUDY_ALPHA == .05 / (208 * 209)
    assert report['serial_bootstrap_lower'] == .25
    assert set(report['every_fixed_rival']) == {'x', 'y'}
