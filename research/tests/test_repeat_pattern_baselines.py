"""Synthetic, participant-local tests for the six-bit joint competitors."""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from scripts import repeat_pattern_baselines as local
from scripts import repeat_pattern_target as target


@pytest.fixture(scope='module')
def coupled():
    # The input selects different PAIRS of patterns. Each marginal stays at 1/2.
    classes = np.tile([0, 63, 21, 42], 32)
    x = np.ones((128, 7), dtype=int)
    x[np.isin(classes, [21, 42]), 0] = 10
    y = target.BITS[classes].astype(int) * 100
    query = np.tile(x[[0, 2]], (384, 1))
    np.testing.assert_array_equal(target.codes(y, target.thresholds(y)), classes)
    return x, y, query, local.predict(x, y, query)


def test_conditional_patterns_differ_despite_identical_marginals(coupled):
    _, _, _, field = coupled
    np.testing.assert_allclose(field['local_empirical'][:, [0, 63, 21, 42]], .25)
    np.testing.assert_allclose(field['local_independent'], 1/64)
    for key in ('local_neighbors_log_8', 'local_neighbors_rank_32', 'local_kernel_clr',
                'local_ridge_10', 'local_logit_32', 'local_extra_8', 'local_forest_2', 'local_leaf'):
        p = field[key]
        assert np.all(p[::2, 0] + p[::2, 63] > .8), key
        assert np.all(p[1::2, 21] + p[1::2, 42] > .8), key
    # All equidistant neighbors receive equal weight, even across the k boundary.
    np.testing.assert_allclose(field['local_neighbors_log_8'][0, [0, 63]], .5)
    assert field['local_chain'][:, [0, 63, 21, 42]].sum(1).min() > .5
    np.testing.assert_allclose(field['local_bit_product'], 1/64, atol=1e-7)
    for key in ('local_smoothed', 'local_forest_smoothed', 'local_leaf_smoothed'):
        assert np.all(field[key] > 0)


def test_registered_probabilities_deterministic_without_input_mutation():
    rng = np.random.default_rng(221)
    x = rng.poisson(5, (128, 7))
    y = rng.poisson(12, (128, 6))
    y[:, 2] = 0  # one constant output, while other bits vary
    query = rng.poisson(6, (768, 7))
    copies = [a.copy() for a in (x, y, query)]
    field = local.predict(x, y, query)
    repeat = local.predict(x, y, query)
    assert list(field) == local.METHODS == list(repeat)
    assert len(set(local.METHODS)) == 25
    assert all('+' not in k and ':' not in k for k in field)
    for name, p in field.items():
        assert p.shape == (768, 64) and np.isfinite(p).all()
        assert p.min() >= 0 and p.max() <= 1
        np.testing.assert_allclose(p.sum(1), 1, atol=2e-7)
        np.testing.assert_array_equal(repeat[name], p)
    for a, copy in zip((x, y, query), copies):
        np.testing.assert_array_equal(a, copy)
    encoded = target.codes(y, target.thresholds(y))
    np.testing.assert_allclose(field['local_empirical'][0], np.bincount(encoded, minlength=64)/128)
    assert not field['local_logit_8'][:, target.BITS[:, 2] == 1].any()


def test_single_class_and_tied_features():
    x, y = np.ones((128, 7), int), np.zeros((128, 6), int)
    query = np.ones((768, 7), int)
    for key, p in local.predict(x, y, query).items():
        assert np.all(p[:, 0] > .9), key
        np.testing.assert_allclose(p.sum(1), 1, atol=2e-7)


def test_conditional_matches_direct_enumeration():
    rng = np.random.default_rng(42)
    train, query = rng.normal(size=(128, 7)), rng.normal(size=(5, 7))
    bits = target.BITS[rng.integers(64, size=128)]
    previous = [5, 4, 3]

    def design(x, pattern):
        signs = 2*pattern[:, previous] - 1
        columns = [signs]
        for column in x.T:
            columns.extend((column[:, None], column[:, None]*signs))
        return np.column_stack(columns)

    model = LogisticRegression(C=.125, max_iter=500).fit(design(train, bits), bits[:, 2])
    all_patterns = design(np.repeat(query, 64, axis=0), np.tile(target.BITS, (len(query), 1)))
    direct = model.predict_proba(all_patterns)[:, 1].reshape(len(query), 64)
    np.testing.assert_allclose(local.conditional(train, query, bits, 2, previous), direct, atol=1e-12)
    # Neither the rank transform nor either scaled log view uses other query rows.
    for (x, q), (u, v) in zip(local.views(train**2, query**2), local.views(train**2, query[:1]**2)):
        np.testing.assert_array_equal(x, u)
        np.testing.assert_array_equal(q[0], v[0])


def test_input_validation(coupled):
    x, y, query, _ = coupled
    for invalid in [(x[:-1], y, query), (x, y[:, :-1], query), (x, y, query[:-1]),
                    (x, y.astype(float), query), (-x, y, query)]:
        with pytest.raises(ValueError):
            local.predict(*invalid)
