import numpy as np
from scripts import systems_polysome_library as m


def test_recover_shuffled_profiles_and_one_missing():
    rng = np.random.default_rng(42)
    a = rng.lognormal(size=(6, 300))
    order = np.array([3, 0, 5, 1, 4])
    indices, nearest, scores = m.match(a[order], a)
    np.testing.assert_array_equal(indices, order)
    np.testing.assert_array_equal(nearest, order)
    assert np.min(scores) > .85


def test_change_sign_and_repeat_point():
    rng = np.random.default_rng(651)
    x = rng.normal(size=(5, 120))
    y = -x[:, ::-1]
    direct = [np.corrcoef(u,v)[0,1] for u,v in zip(x,y)]
    values = m.correlations(x,y,np.arange(120)%8)
    np.testing.assert_allclose([row[0] for row in values], [*direct,np.mean(direct)], atol=1e-12)
    reverse = m.correlations(x,-y,np.arange(120)%8)
    np.testing.assert_allclose(-np.array(values)[:,1], np.array(reverse)[:,2], atol=1e-12)


def test_complement():
    rng = np.random.default_rng(44)
    a = rng.lognormal(size=(4, 5, 40))
    x, y = m.contrasts(a, .1)
    a[2:, 0] *= 10000.
    a[:2, 1:] += 37.
    u, v = m.contrasts(a,.1)
    np.testing.assert_array_equal(x[0], u[0])
    np.testing.assert_array_equal(y[0], v[0])
