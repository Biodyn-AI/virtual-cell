"""Small synthetic count panels. Check the law independently, including mixed zero mass."""
import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesRegressor

from scripts.repeat_five_surprise_features import features


def panel(count=64, query=32):
    rng = np.random.default_rng(42)
    x = rng.poisson([.4, .6, 1, .6, .3], (6, count+query, 5)).astype(float)
    x[:, :, 2] += 1
    x[:, 0] = [1, 0, 0, 0, 0]
    x[:, count] = [2, 0, 0, 0, 0]
    return x


def test_rebuild_held_group_and_check_mixture_before_conditioning():
    x = panel()
    conditional, marginal, gap = features(x, 64)
    assert gap < 1.e-11 and conditional.dtype == marginal.dtype == np.float64
    assert conditional.shape == marginal.shape == (6, 96, 10)
    train = x[[0, 2, 3, 5], :64].reshape(-1, 5)
    unequal = False
    for target in range(5):
        forest = ExtraTreesRegressor(n_estimators=32, min_samples_leaf=16, max_features=1.,
                                     bootstrap=False, random_state=58805+target, n_jobs=1)
        law = train[:, target]
        inputs = np.log1p(np.delete(train, target, axis=1))
        forest.fit(inputs, np.log1p(law))
        leaves = forest.apply(inputs)
        for i in (1, 4):
            q = np.delete(x[i], target, axis=1)
            nodes = forest.apply(np.log1p(q))
            for k in (0, 9, 64, 77):
                y = x[i, k, target]
                # Average the full empirical probability masses before any positive restriction.
                hit = leaves == nodes[k]
                mass = hit / hit.sum(axis=0)
                if not q[k].any():
                    unequal |= np.ptp(mass[law > 0].sum(axis=0)) > 1.e-5
                for out, weights in ((conditional, mass.mean(1)), (marginal, np.ones(len(law)))):
                    if not q[k].any():
                        weights[law == 0] = 0
                    weights /= weights.sum()
                    expected = [weights @ np.sign(y-law), weights @ (y == law)]
                    np.testing.assert_allclose(out[i, k, [target, 5+target]], expected, atol=1e-12, rtol=0.)
    assert unequal


def test_no_peer_in_an_excluded_group_and_no_training_on_queries():
    x = panel()
    saved = x.copy()
    baseline = features(x, 64)
    np.testing.assert_array_equal(x, saved)
    x[3, :64] = 222
    changed = features(x, 64)
    for before, after in zip(baseline[:2], changed[:2]):
        np.testing.assert_array_equal(before[0], after[0])
        assert np.any(before[1] != after[1])
    saved[:, 64:] = 999
    changed = features(saved, 64)
    for before, after in zip(baseline[:2], changed[:2]):
        np.testing.assert_array_equal(before[:, :64], after[:, :64])


def test_no_positive_leaf_falls_back_to_positive_marginal_then_one():
    x = np.zeros((3, 67, 5))
    x[:, :32, 1] = 1
    x[:, 32:64, 1] = 100
    x[:, 32:48, 0] = 1
    x[:, 48:64, 0] = 3
    x[:, 64:, 0] = [1, 2, 3]
    # Other four zero lead to leaves with only focal zeros.
    for arr in features(x, 64)[:2]:
        np.testing.assert_allclose(arr[0, 64:][:, [0, 5]], [[-.5,.5],[0.,0.],[.5,.5]])
    x[:, :64, 0] = 0
    for arr in features(x, 64)[:2]:
        np.testing.assert_array_equal(arr[0, 64:][:, [0, 5]], [[0,1],[1,0],[1,0]])
        # A nonempty context allows the focal zero.
        np.testing.assert_array_equal(arr[0, 0, [0, 5]], [0,1])


@pytest.mark.parametrize('count,query', [(64,32), (96,32), (128,1), (128,44)])
def test_ties_and_shapes(count, query):
    x = np.ones((3, count+query, 5))
    c,m,gap = features(x, count)
    assert c.shape == m.shape == (3, count+query, 10) and gap < 1.e-11
    for arr in (c,m):
        np.testing.assert_array_equal(arr[:, :, :5], 0.)
        np.testing.assert_array_equal(arr[:, :, 5:], 1.)


@pytest.mark.parametrize('value', [-1., .125, np.nan, np.inf])
def test_bad_entry(value):
    x = panel()
    x[1, 33, 2] = value
    with pytest.raises(ValueError):
        features(x, 64)


def test_empty_row_or_wrong_axis():
    x = panel()
    for bad, count in [(x[0],64), (x[:1],64), (x,96), (x,73), (x[:,:,:4],64)]:
        with pytest.raises(ValueError):
            features(bad, count)
    x[1, 95] = 0
    with pytest.raises(ValueError):
        features(x, 64)
