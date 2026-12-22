import numpy as np
import pytest
from scipy.stats import rankdata

from scripts.repeat_percentile_neighborhood import NAMES, fit, neighbors, estimate
from scripts.repeat_percentile_cohort import correct


def brute_force(counts, n):
    ranks = rankdata(counts, axis=0)
    out = np.empty((len(counts), 12))
    for row in range(len(counts)):
        others = np.delete(np.arange(len(counts)), row)
        for column in range(6):
            offset = np.delete(ranks[others]-ranks[row], column, axis=1)
            distance = (offset**2).sum(1)
            boundary = sorted(distance)[n-1]
            inside = np.sum(distance < boundary)
            weight = np.select([distance < boundary, distance == boundary],
                               [1., (n-inside)/np.sum(distance == boundary)])
            values = counts[others, column]
            x = np.log1p(values.astype(float))
            below = (values < counts[row, column])+.5*(values == counts[row, column])
            out[row, column] = np.sqrt(12)*(np.average(below, weights=weight)-.5)
            out[row, 6+column] = np.sqrt(np.average((x-np.average(x, weights=weight))**2,
                                                    weights=weight))
    return out


def test_visible_neighbors_agree_with_naive_for_ties_and_permutations():
    rng = np.random.default_rng(42)
    counts = rng.integers(0, 3, size=(42, 6), dtype=np.uint16)
    counts[:15] = counts[0]
    for k in (1, 7, 32, 41):
        expected = brute_force(counts, k)
        p = rng.permutation(len(counts))
        np.testing.assert_allclose(neighbors(counts[p], k), expected[p], atol=1e-12)


def test_self_is_excluded_and_omitted_axis_is_not_used_for_search():
    counts = np.zeros((35, 6), dtype=int)
    counts[0, 0] = 100
    out = neighbors(counts)
    assert out[0, 0] == np.sqrt(12)/2 and out[0, 6] == 0.
    np.testing.assert_allclose(out[1:, 0], -np.sqrt(12)/68)
    assert (out[:, 1:6] == 0).all()
    for invalid in [counts[:32], counts[:, :5], counts.astype(float), -counts]:
        with pytest.raises(ValueError):
            neighbors(invalid)


def test_no_added_kernel_reproduces_earlier_fixed_predictions():
    rng = np.random.default_rng(33)
    visible = [rng.normal(size=(n, 18)) for n in (134, 139)]
    counts = [rng.random((len(x), 6)) for x in visible]
    prior = [rng.random(x.shape) for x in counts]
    y = [rng.integers(0, 8, (128, 6)) for _ in visible]
    expected = correct(visible, counts, prior, y)[0]['cohort_fixed']
    actual = estimate(visible, counts, prior, y, None)
    for left, right in zip(expected, actual, strict=True):
        np.testing.assert_allclose(left, right, rtol=0., atol=1e-12)
    extra = [rng.normal(size=(len(x), 12)) for x in visible]
    updated = estimate(visible, counts, prior, y, extra)
    assert np.abs(updated[0]-actual[0]).max() > 1e-5
    with pytest.raises(ValueError):
        estimate(visible, counts, prior, y, [extra[0], extra[1][:-1]])


def test_isolated_fit_uses_one_extension_and_excludes_receiving_site():
    rng = np.random.default_rng(8)
    history = {}
    for i in range(6):
        x = rng.normal(size=(100, len(NAMES)))
        history[i] = x.T @ x
    learned = fit(history, 2, NAMES)
    history[2][:] = np.nan
    hidden = fit(history, 2, NAMES)
    assert len(learned) == 3
    for i, (k, values) in enumerate(learned.items()):
        np.testing.assert_array_equal(values, hidden[k])
        np.testing.assert_allclose(values.sum(), 1.)
        assert set(np.flatnonzero(values[70:])) == {i}
