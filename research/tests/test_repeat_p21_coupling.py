import numpy as np
from repeat_p21_coupling import turnover, donor_features


def test_constant_driver_eliminates_coupling_and_respects_fluorescence_units():
    rng = np.random.default_rng(80)
    y = rng.normal(100., 2., (4, 19))
    flat = np.ones_like(y)
    coupled = turnover(y, flat, 1.5)
    ablated = turnover(y, flat, 1.5, True)
    np.testing.assert_array_equal(coupled, ablated)
    np.testing.assert_allclose(turnover(5+3*y, flat, 1.5), 5+3*coupled)


def test_driver_lag_predicts_accumulation():
    record = np.array([0, .1, .6, 1, .8, .3, .15, .12, .4, .8, 1., .6, .2, .15, .5, .9, 1., .7, .4])
    src = record[None,:]
    observed = np.cumsum(src, axis=1)
    assert np.isfinite(turnover(observed, src, .5)).all()
    assert not np.allclose(turnover(observed, src, .5), turnover(observed, src, .5, True))
    np.testing.assert_allclose(donor_features(src), donor_features(400 + 3*src), atol=1e-12)
