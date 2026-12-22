"""Specialist checks need to retain the other nominee and exclude self-mixtures."""
import numpy as np
import pytest

from scripts.repeat_surface_specialist_replay import clustered, integrate_added, merge


def test_distance_replay_includes_overflow_and_mixed_distributions():
    rng = np.random.default_rng(42)
    grid = np.array([0, 3, 10])
    y = np.array([[0, 3], [8, 21], [10, 4]])
    values = np.sort(rng.random((4, 3, 2, 2)), axis=-1).astype('f')
    specialist = values[-1]
    direct = [specialist] + [(specialist.astype(float) + model) / 2 for model in values[:-1]]
    expected = [(((model.astype(float) - (y[..., None] <= grid[:-1]))**2)
                 @ np.diff(np.log1p(grid))).mean() for model in direct]
    replay = integrate_added(values[:-1], specialist, y, grid)
    np.testing.assert_allclose(replay, expected, rtol=0, atol=1e-14)


def test_merge_filters_nominee_and_retains_all_other_pairs():
    labels = ['b', 'c', 'b+c', 'a']
    original = np.array([[2, 3, 4, 1]])
    extra = np.array([[5, 6, 7, 8]])
    names, values = merge(labels, original, ['a', 'b', 'c'], extra)
    assert names == ['b', 'c', 'b+c', 'cytovi', 'cytovi+b', 'cytovi+c', 'a']
    np.testing.assert_array_equal(values, [[2, 3, 4, 5, 7, 8, 1]])
    with pytest.raises(ValueError):
        merge(labels, original, ['a', 'c', 'c'], extra)


def test_cluster_draws_repeat_all_participants_without_reweighting_them():
    pools = np.array(['b', 'a', 'b', 'b'])
    losses = np.array([[.4, .5, .42], [.6, .3, .4], [.2, .5, .38], [.35, .7, .31]])
    counts = np.random.default_rng(209).multinomial(2, [.5, .5], 512)
    sample = []
    for a, b in counts:
        weights = np.where(pools == 'a', a, b)
        avg = np.average(losses, axis=0, weights=weights)
        sample.append(avg[:-1].min() - avg[-1])
    stats = clustered(losses, pools, draws=512)
    np.testing.assert_allclose(stats['interval95'], np.quantile(sample, [.025, .975]))
    np.testing.assert_allclose(stats['leave_one_group_gain'], [-.16/3, -.10])
    np.testing.assert_allclose(stats['gain'], .01)
