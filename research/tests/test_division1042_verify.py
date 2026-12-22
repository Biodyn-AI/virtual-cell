import numpy as np
from scripts import division1042 as m
from scripts import division1042_verify as audit


def test_independent_temporal_features():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(90,4,2))
    center = rng.normal(size=20)
    for site in range(3):
        for mode in m.FITS:
            expected = m.design(m.features(x),center,site,mode)
            np.testing.assert_allclose(audit.features(x,center,site,mode),expected,atol=1.e-14)


def test_independent_reselection_matches_brute_force():
    rng = np.random.default_rng(42)
    old = rng.random((3,150426))
    added = rng.random((3,74))
    chance = rng.random(3)
    weights = np.array([[1.,0.,0.],[.3,.5,.2]])
    table = audit.reduce(weights,old,added,chance)
    np.testing.assert_allclose(table[:,-8],(weights@np.column_stack((old,added))).min(1))
    np.testing.assert_allclose(table[:,-7],(weights@np.column_stack((old,added[:,:38]))).min(1))
    np.testing.assert_allclose(table[:,-2],(weights@added[:,[38,39,46]]).min(1))
