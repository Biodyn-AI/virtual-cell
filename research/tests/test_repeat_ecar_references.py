from itertools import permutations

import numpy as np
import pytest

from scripts.repeat_ecar_references import triples, panel, features, fit, predict


def example():
    rng = np.random.default_rng(59)
    x = rng.normal(size=(8, 8))
    x[:, 6:] = np.arange(16).reshape(8, 2)
    y = 10+x[:, 0]+rng.normal(size=8)
    return x, y


def test_all_ordered_pairs_give_equal_weight_to_every_eligible_well():
    for n in (4, 6):
        order = triples(n)
        assert sorted(map(tuple, order)) == list(permutations(range(n), 3))
        for column in order.T:
            assert np.unique(np.bincount(column)).tolist() == [(n-1)*(n-2)]
    with pytest.raises(ValueError):
        triples(3)


def test_current_target_never_enters_covariates():
    x, y = example()
    order = triples(len(y))
    order = order[order[:, 2] == 3]
    bank = panel(x, y, 'B_T40', order)
    changed = y.copy()
    changed[3] = 10000.
    updated = panel(x, changed, 'B_T40', order)
    for a, b in zip(bank, updated, strict=True):
        np.testing.assert_array_equal(a, b)
    assert bank[0].shape == (42, 49) and bank[1].shape == (42, 10)
    with pytest.raises(ValueError):
        panel(x, y, 'B', np.array([[0, 1, 0]]))


def test_feature_invariance_and_training_recovery():
    x, y = example()
    order = triples(len(x))
    a, geo = panel(x, y, 'B', order)
    b, rev = panel(x, y, 'B', order[:, [1, 0, 2]])
    f = features(a, geo)
    np.testing.assert_allclose(f, features(b, rev), atol=1e-12)
    coef = fit(a, geo, y[order[:, 2]], np.ones(len(a)))
    np.testing.assert_allclose(predict(coef, a, geo), predict(coef, b, rev), atol=1e-12)
    exact = fit(a, geo, f[:, 0]+a[:, 29], np.ones(len(a)))
    np.testing.assert_allclose(predict(exact, a, geo), f[:, 0]+a[:, 29], atol=1e-12)
    with pytest.raises(ValueError):
        fit(a, geo, y, np.ones(len(a)))
