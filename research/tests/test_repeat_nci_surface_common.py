import numpy as np
import pytest

from scripts.repeat_nci_surface_common import combine
from scripts.repeat_nci_surface_stack import predict


def test_overlapping_models_share_mass_after_reordering():
    z = np.random.default_rng(42).normal(size=(13, 8, 3))
    pooled = np.repeat([[.2, .5, .3]], 8, axis=0)
    neural = np.column_stack((np.linspace(0, 1, 8), np.linspace(1, 0, 8)))
    w = combine(['a', 'b', 'c'], pooled, ['c', 'a'], neural)
    expected = .5*predict(z, pooled) + .5*predict(z[:, :, [2, 0]], neural)
    np.testing.assert_allclose(predict(z, w), expected, atol=1e-14)
    np.testing.assert_allclose(w.sum(1), 1)
    np.testing.assert_array_equal(w[:, 1], .25)


@pytest.mark.parametrize('bad', ['unknown', 'duplicate', 'negative', 'nan', 'shape', 'unpooled'])
def test_fails_closed_on_ambiguous_mixtures(bad):
    a = np.repeat([[.5, .5]], 8, axis=0)
    b = a.copy()
    labels = ['a', 'b']
    if bad == 'unknown':
        labels[1] = 'new'
    if bad == 'duplicate':
        labels[1] = 'a'
    if bad == 'negative':
        b[0] = [-.1, 1.1]
    if bad == 'nan':
        a[0, 1] = np.nan
    if bad == 'shape':
        b = b[:-1]
    if bad == 'unpooled':
        a[0] = [.4, .6]
    with pytest.raises(ValueError):
        combine(['a', 'b'], a, labels, b)
