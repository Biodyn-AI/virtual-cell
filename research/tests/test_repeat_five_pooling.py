import numpy as np
import pytest
from scripts.repeat_five_pooling import (METHODS, profile, peer_weights, leave_out, optimum, pooling,
                                          apply, GRID, WIDTHS, PRIOR)


def panel():
    rng = np.random.default_rng(522)
    y = rng.integers(43, size=(5, 128, 6))
    weight = rng.uniform(.25, 2., (5, 128))
    weight /= weight.mean(1, keepdims=True)
    visible = rng.normal(size=(5, 10))
    return y, weight, visible


def test_neighbors_exclude_self_and_normalize_columns():
    x = np.arange(640).reshape(128, 5)
    q = np.tile([0, 3, 5, 10, 0], (7, 1))
    v = np.vstack([x, q])
    np.testing.assert_allclose(profile(x, q), np.r_[np.log1p(v).mean(0), (v > 0).mean(0)])
    _, _, z = panel()
    z[:, 1] = 0.
    weights = peer_weights(z)
    np.testing.assert_allclose(weights.sum(1), 1.)
    np.testing.assert_array_equal(weights.diagonal(), np.zeros(5))
    for j in range(len(z)):
        direct = np.array([np.exp(-np.mean(((p-z[j])/z.std(0).clip(.05))**2)) for p in z])
        direct[j] = 0.
        np.testing.assert_allclose(weights[j], direct/direct.sum())
    with pytest.raises(ValueError):
        peer_weights(z[:1])


def test_literal_deletions_and_hidden_row_invariance():
    cells, weights, _ = panel()
    y, w = cells[0], weights[0]
    reduced = leave_out(y, w)
    for i in range(len(y)):
        keep = np.arange(128) != i
        numerator = .25 * PRIOR + ((y[keep, :, None] <= GRID[:-1]) * w[keep, None, None]).sum(0)
        np.testing.assert_allclose(reduced[i], numerator/(.25 + w[keep].sum()), atol=1e-14)
    y[13] += 500
    np.testing.assert_allclose(reduced[13], leave_out(y, w)[13], atol=1e-14)


def test_quadratic_constrained_optimum_for_both_boundaries_and_interior():
    fractions, gap = optimum(np.array([2., 2., 2., 0.]), np.array([-1., .4, 3., 0.]))
    np.testing.assert_allclose(fractions, [0., .2, 1., 0.])
    assert gap < 1e-12


def test_all_borrowing_rules_preserve_monotone_probabilities_and_nominee_minimizes_loss():
    y, w, z = panel()
    cuts, stats = pooling(y, w, z)
    assert cuts.shape == (5, 8, 6, 64) and METHODS[-1] == 'pool_joint'
    assert 0. <= cuts.min() <= cuts.max() <= 1.+1e-12 and np.diff(cuts, axis=-1).min() >= -1e-12
    a = np.array(stats['pool_joint']['fraction'])
    own = np.stack([(.25*PRIOR + (wt[:, None, None]*(v[:, :, None] <= GRID[:-1])).sum(0))
                    /128.25 for v, wt in zip(y, w)])
    target = np.einsum('ij,jmk->imk', peer_weights(z), own)
    np.testing.assert_allclose(cuts[:, -1], (1-a[:, None])*own + a[:, None]*target, atol=1e-14)
    recovered = np.stack([leave_out(v, wt) for v, wt in zip(y, w)])
    error = recovered - (y[:, :, :, None] <= GRID[:-1])
    delta = target[:, None] - recovered
    def loss(b):
        return (((error + b*delta)**2) @ WIDTHS).mean((0, 1))
    for b in np.linspace(0, 1, 21):
        assert np.all(loss(a[:, None]) <= loss(b) + 1e-12)
    order = [4, 2, 0, 3, 1]
    other, _ = pooling(y[order], w[order], z[order])
    select = [i for i, method in enumerate(METHODS) if method != 'pool_rotated']
    np.testing.assert_allclose(other[:, select], cuts[order][:, select], atol=1e-11, rtol=0.)


def test_identical_markers_and_balanced_bin_marginals():
    y, w, z = panel()
    y[:, :, 0] = 0
    cuts, _ = pooling(y, w, z)
    p = np.full((3, 6, 16), 1/16.)
    p[0, :, 0] += .04
    p[0, :, 1] -= .04
    p[1, :, 1] += .04
    p[1, :, 0] -= .04
    predictions, gap = apply(cuts[0], p)
    np.testing.assert_allclose(predictions.mean(1), cuts[0], atol=1e-12)
    assert gap < 1e-12
    p[0, 0, 0] -= .01
    with pytest.raises(ValueError):
        apply(cuts[0], p)
