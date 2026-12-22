"""Within-panel predictions require only permitted inputs and two checkpoints."""
import numpy as np
import pytest
import torch

from scripts import repeat_five_forecasts as forecasts
from scripts.repeat_five_rank import RankNet


def models():
    torch.manual_seed(34)
    return [(RankNet().double(), RankNet(False).double()) for _ in range(2)]


def packet():
    rng = np.random.default_rng(42)
    return dict(x=rng.poisson(1, (128, 5)), y=rng.poisson(2, (128, 6)),
                query=rng.poisson(1, (53, 5)))


def test_reference_order_and_direct_signal():
    p = packet()
    nets = models()
    shift = np.roll(np.arange(128), 17)
    first, ref = forecasts.neural(p, nets, shift)
    rotated, other = forecasts.neural(dict(p, y=p['y'][shift]), nets, shift)
    np.testing.assert_array_equal(first['direct'], rotated['direct'])
    np.testing.assert_array_equal(ref, other)
    assert np.max(abs(first['conditioned']-rotated['conditioned'])) > 1e-4
    np.testing.assert_allclose(first['conditioned'], (first['seed_a']+first['seed_b'])/2)
    assert ref.shape == (128, 6)
    with pytest.raises(ValueError):
        forecasts.neural(dict(p, targets=p['y']), nets, shift)


def test_gaussian_correction_matches_closed_form():
    from scipy.spatial.distance import cdist
    rng = np.random.default_rng(423)
    x, q = rng.normal(size=(19, 15)), rng.normal(size=(11, 15))
    error = rng.normal(size=(19, 6))
    k = lambda a, b: np.exp(-cdist(a, b, metric='sqeuclidean')/30)
    expected = k(q,x) @ np.linalg.inv(4*np.eye(19)+k(x,x)) @ error
    np.testing.assert_allclose(forecasts.kernel(x,error,q), expected, atol=1e-12)


def test_roster_projection_and_row_reversal():
    p = packet()
    nets = models()
    cohort = [p, dict(p, y=p['y']+1)]
    params = dict(trees=4, rounds=3)
    left = forecasts.issue(cohort, nets, **params)
    right = forecasts.issue([dict(p, query=p['query'][::-1]), cohort[1]], nets, **params)
    assert len(left) == len(cohort)
    assert tuple(left[0]) == forecasts.METHODS and len(left[0]) == 18
    for name, a in left[0].items():
        assert a.shape == (53,6) and 0 <= a.min() <= a.max() <= 1
        np.testing.assert_allclose(a.mean(0), .5, atol=1.e-12)
        np.testing.assert_allclose(a, right[0][name][::-1], atol=1.e-10, rtol=0.)
