import numpy as np
from scripts import division1047 as m
from scripts import division1047_verify as audit


def test_backward_smoothing_matches_literal_forward_backward():
    rng = np.random.default_rng(42)
    a,e = m.initial()
    for k in (1,4,8):
        token = rng.integers(0,9,size=(87,k))
        ta,te = m.expect(token,a,e)
        aa,ee = audit.smooth(token,a,e)
        np.testing.assert_allclose(aa,ta,atol=1.e-12)
        np.testing.assert_allclose(ee,te,atol=1.e-12)
        np.testing.assert_allclose(aa.sum(),87*(k-1))
        np.testing.assert_allclose(ee.sum(),87*k)


def test_independent_features_match_all_model_variants():
    rng = np.random.default_rng(1047)
    levels = [(m.normalize(rng.random((5,6))),m.normalize(rng.random((5,6))),rng.random((5,6)))
              for _ in range(2)]
    for mode in m.FITS:
        expected = m.features(levels,mode,slice(0,5))
        np.testing.assert_allclose(audit.features(levels,mode),expected,atol=1.e-14)


def test_independent_reselection_matches_brute_force():
    rng = np.random.default_rng(42)
    old = rng.random((3,150426))
    added = rng.random((3,111))
    chance = rng.random(3)
    weights = np.array([[1.,0.,0.],[.3,.5,.2]])
    table = audit.reduce(weights,old,added,chance)
    np.testing.assert_allclose(table[:,-8],(weights@np.column_stack((old,added))).min(1))
    np.testing.assert_allclose(table[:,-7],(weights@np.column_stack((old,added[:,:75]))).min(1))
    np.testing.assert_allclose(table[:,-2],(weights@added[:,[75,76,83]]).min(1))
