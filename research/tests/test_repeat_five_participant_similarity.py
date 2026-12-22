"""Verify participant similarity from synthetic paired measurements only."""
from math import sqrt

import numpy as np
import pytest

from scripts.repeat_five_participant_similarity import similarity


def panel(people=5, n=11):
    rng = np.random.default_rng(593)
    x = rng.poisson([.5, 1, 2, 1, .2], (people, n, 5))
    y = rng.poisson([.9, .3, 1, 2, 1, .2], (people, n, 6))
    x[0, :, 1] = 4
    y[1, :, 0] = 0
    # This varied but individually constant column requires the marginal floor.
    y[:, :, 5] = np.arange(people)[:, None]
    return x, y


def literal(x, y, focal, marginal):
    """Scalar oracle using pair comparisons and pairwise log differences."""
    people, n, _ = x.shape
    targets = [k for k in range(6) if k != focal]

    def ranks(column):
        # Twice the centered midrank equals the number smaller minus the number larger.
        return [sum(int(a > b) - int(a < b) for b in column) for a in column]

    def corr(left, right):
        a, b = ranks(left), ranks(right)
        size = sqrt(sum(i*i for i in a)*sum(j*j for j in b))
        return sum(i*j for i, j in zip(a, b))/size if size else 0.

    if marginal:
        log = np.log1p(y.astype(float))
        profiles = []
        for k in targets:
            squares = sum((r[i]-r[j])**2 for r in log[:, :, k]
                          for i in range(n) for j in range(i))
            sd = max(.15, sqrt(squares/(people*n*(n-1))))
            profiles.append([sum(r)/n/sd for r in log[:, :, k]])
        noise = 5/n
    else:
        profiles = [[corr(a[:, j], b[:, k]) for a, b in zip(x, y)]
                    for j in range(5) for k in targets]
        noise = 25/(n-1)
    rows = list(zip(*[[a-sum(p)/people for a in p] for p in profiles]))
    norm = [sqrt(sum(v*v for v in row)+noise) for row in rows]
    expected = np.eye(people)
    for i, a in enumerate(rows):
        for j, b in enumerate(rows[:i]):
            expected[i, j] = expected[j, i] = sum(v*w for v, w in zip(a, b))/(norm[i]*norm[j])
    return expected


@pytest.mark.parametrize('n', [2, 11])
def test_independent_covariance_and_marginal_formulas(n):
    x, y = panel(n=n)
    expected_x, expected_y = x.copy(), y.copy()
    out = similarity(x, y)
    assert set(out) == {'association', 'rotated', 'marginal'}
    for k in range(6):
        expected = literal(x, y, k, False)
        shifted = np.arange(len(x))-1
        np.testing.assert_allclose(out['association'][k], expected, atol=1e-13, rtol=0.)
        np.testing.assert_allclose(out['rotated'][k], expected[shifted][:, shifted], atol=1e-13, rtol=0.)
        np.testing.assert_allclose(out['marginal'][k], literal(x, y, k, True), atol=1e-13, rtol=0.)
    np.testing.assert_array_equal(x, expected_x)
    np.testing.assert_array_equal(y, expected_y)


@pytest.mark.parametrize('people,n', [(1, 2), (17, 64), (39, 96), (19, 128)])
def test_shape_and_positive_semidefinite(people, n):
    x, y = panel(max(people, 2), n)
    for m in similarity(x[:people].astype(float), y[:people].astype(float)).values():
        assert m.shape == (6, people, people) and m.dtype == np.float64
        assert np.isfinite(m).all() and np.abs(m).max() <= 1.+1e-14
        np.testing.assert_array_equal(m.diagonal(axis1=1, axis2=2), 1.)
        np.testing.assert_allclose(m, m.swapaxes(1, 2), atol=1e-14, rtol=0.)
        assert np.linalg.eigvalsh(m).min() >= -1.e-12


def test_constant_counts_give_identity():
    x, y = panel()
    for m in similarity(x*0, y*0+2).values():
        np.testing.assert_array_equal(m, np.tile(np.eye(len(x)), (6, 1, 1)))


def test_exclusion_of_each_focal_count_and_nontrivial_use_of_others():
    x, y = panel()
    original = similarity(x, y)
    for k in range(6):
        altered = y.copy()
        altered[:, :, k] = 2*x[:, :, 0]+7
        updated = similarity(x, altered)
        for name in original:
            np.testing.assert_array_equal(updated[name][k], original[name][k])
            assert np.max(np.abs(updated[name] - original[name])) > .001


def test_permutations_preserve_alignment_except_fixed_rotation():
    x, y = panel()
    out = similarity(x, y)
    rows = np.array([3, 2, 0, 4, 1])
    cells = np.random.default_rng(594).permuted(np.tile(np.arange(x.shape[1]), (len(x), 1)), axis=1)
    targets = [5, 1, 4, 2, 0, 3]
    a = x[rows[:, None], cells][:, :, ::-1]
    b = y[rows[:, None], cells][:, :, targets]
    permuted = similarity(a, b)
    for key in ('association', 'marginal'):
        expected = out[key][targets][:, rows][:, :, rows]
        np.testing.assert_allclose(permuted[key], expected, atol=1.e-13, rtol=0.)
    np.testing.assert_array_equal(permuted['rotated'], np.roll(permuted['association'], 1, (1, 2)))


@pytest.mark.parametrize('value', [-1., .125, np.nan, np.inf])
def test_invalid_counts(value):
    for i in (0, 1):
        inputs = [v.astype(float) for v in panel()]
        inputs[i][0, 1, 0] = value
        with pytest.raises(ValueError):
            similarity(*inputs)


def test_invalid_shapes():
    x, y = panel()
    for a, b in [(x[0], y), (x, y[0]), (x[:-1], y), (x, y[:, :-1]), (x[:0], y[:0]),
                 (x[:, :1], y[:, :1]), (x[:, :, :-1], y), (x, y[:, :, :-1])]:
        with pytest.raises(ValueError):
            similarity(a, b)
