"""Study 754. A private score cannot supply held-gene intensities to a forecast."""
import numpy as np
import pytest

from scripts import systems_serum_split as split


def fixture(r=4):
    chrom = np.repeat([f'chr{i}' for i in range(10)], 5)
    v = np.random.default_rng(754).integers(0, 9, size=(len(chrom), 2, 2, r)).astype(float)
    v[2] = 0
    return v, split.split_axis(chrom)


@pytest.mark.parametrize('r', [2, 4])
@pytest.mark.parametrize('q', [.1, 1.])
def test_literal_labels_features_and_measurement(r, q):
    v, groups = fixture(r)
    for outer in range(4):
        train = np.flatnonzero(groups != outer)
        test = np.flatnonzero(groups == outer)
        fit = split.training(v, groups, (outer,), q)
        answer = split.score(v, groups, outer, q)
        np.testing.assert_array_equal(fit['indices'], train)
        np.testing.assert_array_equal(answer['indices'], test)
        assert not set(fit) - {'indices', 'labels', 'x'}
        for i in range(r):
            def level(g, state, frac, j):
                x = v[train, state, frac, j]
                return np.log2(1 + v[g, state, frac, j]/(q*np.median(x[x > 0])))

            def delta(g, frac, j):
                return level(g, 1, frac, j) - level(g, 0, frac, j)

            def target(g, frac):
                return np.mean([delta(g, frac, j) for j in range(r) if j != i], axis=0)

            query = split.query(v[:, 0, :, i], groups, (outer,), q)
            np.testing.assert_array_equal(test, query['indices'])
            assert set(query) == {'indices', 'x'}
            for g, label, x in ((train, fit['labels'], fit['x'][:, i]),
                                 (test, answer, query['x'])):
                t, p = [level(g, 0, k, i) - np.log2(1+1/q) for k in range(2)]
                expected = np.column_stack((t, p, t-p, v[g, 0, :, i] > 0, np.zeros(len(g))))
                np.testing.assert_allclose(x, expected, atol=1e-14)
                np.testing.assert_allclose(label['total'][:, i], target(g, 0), atol=1e-14)
                np.testing.assert_allclose(label['poly'][:, i], target(g, 1), atol=1e-14)
                np.testing.assert_allclose(label['y'][:, i], target(g, 1)-target(g, 0), atol=1e-14)
            np.testing.assert_allclose(answer['reference'][:, i], delta(test, 1, i)-delta(test, 0, i))
        if groups[2] == outer:
            assert not answer['y'][test == 2].any()


def test_no_held_signal_inner_or_outer():
    v, groups = fixture()
    for held in ((0,), (0, 2)):
        changed = v.copy()
        changed[np.isin(groups, held)] *= 1e5
        a, b = [split.training(x, groups, held, .1) for x in (v, changed)]
        np.testing.assert_array_equal(a['x'], b['x'])
        for key in a['labels']:
            np.testing.assert_array_equal(a['labels'][key], b['labels'][key])
        # Perturb one query gene. Other queries cannot depend on it.
        changed = v.copy()
        changed[np.flatnonzero(np.isin(groups, held))[0]] = 5e4
        before, after = [split.query(x[:, 0, :, 0], groups, held, .1)['x'] for x in (v, changed)]
        np.testing.assert_array_equal(before[1:], after[1:])


def test_disjoint_scale_and_rotation():
    v, groups = fixture()
    orig = split.score(v, groups, 0, .1)
    changed = v.copy()
    changed[:, :, :, 1] = 177.
    other = split.score(changed, groups, 0, .1)
    np.testing.assert_array_equal(other['y'][:, 1], orig['y'][:, 1])
    scaled = split.score(v*np.arange(1, 17).reshape(2, 2, 4), groups, 0, .1)
    np.testing.assert_allclose(scaled['y'], orig['y'], atol=1e-14)
    permuted = split.score(v[:, :, :, ::-1], groups, 0, .1)
    np.testing.assert_allclose(permuted['y'][:, ::-1], orig['y'], atol=1e-14)


def test_bad_axes_scale_missing_and_wrong_visibility():
    v, g = fixture()
    for x in (v[:, :, :, :3], v[:, 0], v*0, -v, v*np.nan):
        with pytest.raises(ValueError):
            split.training(x, g, (1,), .1)
    for held in ((), (3, 3), (0, 1, 2), (4,)):
        with pytest.raises(ValueError):
            split.training(v, g, held, .1)
    with pytest.raises(ValueError):
        split.query(v, g, (2,), .1)
    with pytest.raises(ValueError):
        split.score(v, g, 0, 0.)
    with pytest.raises(ValueError):
        split.training(v, np.zeros_like(g), (2,), .1)


def test_inner_training_targets_exclude_outer_and_use_inner_scale():
    v, g = fixture()
    outer = 1
    for inner in (0, 2, 3):
        ii = np.flatnonzero(g == inner)
        fold = split.validation(v, g, outer, inner, .1)
        np.testing.assert_array_equal(fold['indices'], ii)
        inner_train = ~np.isin(g, (outer, inner))
        median = np.nanmedian(np.where(v[inner_train] > 0, v[inner_train], np.nan), axis=0)
        levels = np.log2(1 + v[ii]/(.1*median))
        delta = (levels[:, 1, 1]-levels[:, 0, 1]) - (levels[:, 1, 0]-levels[:, 0, 0])
        for r in range(4):
            expected = delta[:, np.arange(4) != r].mean(axis=-1)
            np.testing.assert_allclose(fold['y'][:, r], expected, atol=1e-14)
        unknown = v.copy()
        unknown[g == outer] = np.nan
        np.testing.assert_array_equal(fold['y'], split.validation(unknown, g, outer, inner, .1)['y'])
    with pytest.raises(ValueError):
        split.validation(v, g, 1, 1, .1)
