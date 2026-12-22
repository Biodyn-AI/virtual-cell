import numpy as np
import pytest

from scripts.repeat_percentile_reference import (apply, describe, directions, fit,
                                                  moments, select)


def sample():
    rng = np.random.default_rng(42)
    forecast = rng.uniform(.25, .75, (8, 24, 6, 4))
    z = rng.normal(size=(8, 6, 15))
    base = forecast[..., :2].mean(-1)
    target = base + .3*(forecast[..., 2]-.5)
    site = np.array(list('aaabbccd'))
    return forecast, z, base, target, site


@pytest.mark.parametrize('mode', ['common', 'marker', 'visible', 'reference'])
def test_sufficient_statistics_match_explicit_equal_site_regression(mode):
    p, z, start, target, site = sample()
    g, b = moments(p, start, target)
    rule = fit(g, b, z, site, mode, .001)
    w = np.array([1/(4*(site==k).sum()) for k in site])
    columns = [np.ones((8, 6, 1))]
    if mode != 'common':
        columns.append(np.tile(np.eye(6), (8, 1, 1)))
    if mode in ('visible', 'reference'):
        kept = z[..., 5:] if mode == 'visible' else z
        mean = (w[:, None, None]*kept).mean(1).sum(0)
        std = np.sqrt((w[:, None, None]*(kept-mean)**2).mean(1).sum(0))
        columns.append(((kept-mean)/std).clip(-3, 3)/3)
    design = np.concatenate(columns, axis=-1)
    x = np.einsum('bmk,bnmi->bnmki', design, p-.5).reshape(8*24*6, -1)
    weight = np.repeat(w/(24*6), 24*6)
    xt = x.T*weight
    beta = np.linalg.solve(xt @ x + .001*np.eye(x.shape[1]), xt @ (target-start).ravel())
    expected = (start + (x @ beta).reshape(start.shape)).clip(0, 1)
    np.testing.assert_allclose(apply(rule, p, start, z), expected, atol=1e-12)


def test_reference_summaries_do_not_leak_between_subjects():
    rng = np.random.default_rng(31)
    x = rng.integers(10, size=(16, 6))
    y = rng.integers(11, size=(16, 6))
    q = rng.integers(30, size=(20, 6))
    p = rng.random((20, 6, 4))
    z = describe(x, y, q, p)
    assert z.shape == (6, 15)
    np.testing.assert_allclose(z, describe(x[::-1], y[::-1], q[::-1], p[::-1]))
    zero = describe(x*0, y*0, q, p)
    assert np.isfinite(zero).all()
    np.testing.assert_array_equal(z[:, 5:], zero[:, 5:])
    np.testing.assert_array_equal(zero[:, :5], 0.)
    with pytest.raises(ValueError):
        describe(x, y[:-1], q, p)


def test_validation_excludes_each_site_and_never_uses_held_summaries_for_scaling():
    p, z, start, target, site = sample()
    gram, rhs = moments(p, start, target)
    rule, errors = select(gram, rhs, z, site, 'reference')
    assert rule['penalty'] == min(errors, key=errors.get)
    for penalty, value in errors.items():
        scores = []
        for k in np.unique(site):
            i = site != k
            trained = fit(gram[i], rhs[i], z[i], site[i], 'reference', penalty)
            guess = apply(trained, p[~i], start[~i], z[~i], clip=False)
            scores.append(((guess-target[~i])**2-(start[~i]-target[~i])**2).mean())
        assert value == pytest.approx(np.mean(scores), abs=1.e-12)
    identical = np.full_like(p, .5)
    gram, rhs = moments(identical, start, target)
    tied, _ = select(gram, rhs, z*0, site, 'reference')
    assert np.isinf(tied['penalty'])
    np.testing.assert_array_equal(apply(tied, p, start, z), start)


def test_mixed_directions_are_fixed_before_receiving_queries():
    names = ['many_mix', 'many_direct', 'many_ordinal', 'count_starting_short',
             'count_contextual', 'count_distilled', 'paired', 'sorted']
    bank = {k:np.full((12, 6), i/10) for i,k in enumerate(names)}
    p = directions(bank)
    assert p.shape == (12, 6, 4)
    np.testing.assert_allclose(p[0, 0], [.1, .4, .6, .7])
