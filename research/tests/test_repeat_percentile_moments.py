"""Check visible-marker covariance corrections and the source-only combination."""
import numpy as np
import pytest

from scripts.repeat_percentile_moments import fit, directions
from scripts.repeat_percentile_score import percentile


def packet(rng, n):
    x = rng.integers(0, 7, (128, 6))
    y = rng.integers(0, 4, (128, 6))
    q = rng.integers(0, 8, (n, 6))
    return x, y, q, rng.random((2, n, 6))


def test_matched_moments_give_zero_even_with_ties():
    x, y, _, _ = packet(np.random.default_rng(42), 4)
    x[:, 4] = 0
    p = np.stack([percentile(y)]*2)
    a = directions([(x, y, x, p)]*2)
    np.testing.assert_allclose(a, 0., rtol=0., atol=1e-14)


def test_reference_and_query_orders_and_shared_only_influence():
    rng = np.random.default_rng(50)
    first, second = packet(rng, 35), packet(rng, 113)
    a, b = directions([first, second])
    x, y, q, p = first
    backwards = x[::-1], y[::-1], q[::-1], p[:, ::-1]
    rb, ra = directions([second, backwards])
    np.testing.assert_allclose(ra[:, ::-1], a, atol=1e-12)
    np.testing.assert_allclose(rb, b, atol=1e-12)
    assert a.shape == (4, len(q), 6)
    np.testing.assert_allclose(a.mean(1), 0., atol=1e-12)
    changed = directions([first, packet(rng, 15)])[0]
    np.testing.assert_allclose(changed[:2], a[:2])
    assert np.max(np.abs(changed[2:]-a[2:])) > 1e-6


def test_fit_constrains_only_the_original_inputs_and_excludes_receiving_site():
    rng = np.random.default_rng(25)
    x = rng.normal(size=(6, 90, 72))
    g = dict(enumerate(x.transpose(0, 2, 1) @ x / 90))
    before = fit(g, 3)
    g[3][:] = np.nan
    w = fit(g, 3)
    assert list(w) == ['personal_moments', 'shared_moments', 'moments']
    for k, coefs in w.items():
        np.testing.assert_array_equal(coefs, before[k])
        assert coefs[:68].sum() == pytest.approx(1.)
    assert not np.count_nonzero(w['personal_moments'][70:])
    assert not np.count_nonzero(w['shared_moments'][68:70])
    assert abs(w['moments'].sum()-1.) > 1.e-6
    with pytest.raises(ValueError):
        fit(g, 4)
