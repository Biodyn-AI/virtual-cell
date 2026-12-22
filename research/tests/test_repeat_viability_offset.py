"""Direct checks of the common, drug-specific and noise decomposition."""
import numpy as np
import pytest

from scripts.repeat_viability_offset import shifts, forecast
from scripts.repeat_viability_median import predict


def test_explicit_moments():
    rng = np.random.default_rng(337)
    d = rng.normal(size=(90, 2, 3)) + rng.normal(size=(90, 2, 1)) + rng.normal(size=(90, 1, 1))
    common, axis, components = shifts(d)
    across = np.mean([x*y for pair in d for x in pair[0] for y in pair[1]])
    within = np.mean([row[i]*row[j] for pair in d for row in pair
                      for i in range(3) for j in range(i)])
    expected = [across, within-across, np.mean(d*d)-within]
    assert min(expected) > 0
    np.testing.assert_allclose(components, expected, atol=1e-13)
    # Independent Gaussian projection on the six coordinates.
    block = np.kron(np.eye(2), np.ones((3, 3)))
    cov = across + expected[1]*block + expected[2]*np.eye(6)
    solved = np.linalg.solve(cov, d.reshape(len(d), 6).T)
    np.testing.assert_allclose(common.ravel(), across*solved.sum(0), atol=1e-13)
    np.testing.assert_allclose(axis[..., 0], (expected[1]*block@solved).T[:, ::3], atol=1e-13)


def test_pure_components_and_degenerate():
    common, axis, components = shifts(np.full((12, 2, 3), 4.))
    np.testing.assert_array_equal(common, 4.)
    np.testing.assert_array_equal(axis, 0.)
    assert components == (16., 0., 0.)
    d = np.zeros((8, 2, 3))
    d[:, 0] = 4.
    c, a, _ = shifts(d)
    np.testing.assert_array_equal(c, 0.)
    np.testing.assert_array_equal(a, d[:, :, :1])
    c, a, components = shifts(d*0)
    assert components == (0., 0., 0.) and not c.any() and not a.any()


def test_nominee_and_symmetry():
    rng = np.random.default_rng(29)
    for cap in [True, False]:
        x = rng.uniform(45., 104., (40, 2, 3))
        if cap:
            x = x.clip(max=100.)
        pooled = x - rng.normal(3., 2., x.shape)
        keys = ['shared_no_noise', 'local_only', 'shared_uncorrected_median',
                'shared_full_order', 'pooled_public']
        bank = {k: rng.uniform(55., 93., (40, 3, 3)) for k in keys}
        issued = forecast(x, pooled, bank)
        assert list(issued)[-1] == 'offset' and len(issued) == 7
        c, a, _ = shifts(2*(x-pooled))
        def product(q):
            return predict(x, bank['local_only'], np.arange(len(x)), q, 'uncorrected')
        step = product(2*pooled-x+c+.5*a) - product(pooled)
        expected = ((bank[keys[0]]+bank[keys[1]])/2+.25*step if cap else
                    .25*bank[keys[2]]+.75*bank[keys[3]]+.5*step)
        np.testing.assert_allclose(issued['offset'], expected.clip(0., 100. if cap else None))
        def flip(t):
            return t[::-1].transpose(0, 2, 1)
        reverse = forecast(x[::-1, ::-1], pooled[::-1, ::-1], {k: flip(t) for k, t in bank.items()})
        same = forecast(x, x, bank)
        for k, v in issued.items():
            np.testing.assert_allclose(flip(reverse[k]), v, atol=1e-12, rtol=0.)
            if k != 'offset_public':
                np.testing.assert_allclose(same[k], same['anchor'], atol=1.e-12)
        with pytest.raises(ValueError):
            forecast(x, pooled[:-1], bank)
        with pytest.raises(ValueError):
            forecast(x, pooled, {**bank, 'local_only': bank['local_only'] * np.nan})
