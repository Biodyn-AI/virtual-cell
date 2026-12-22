import numpy as np
from scripts import division1049 as m
from scripts import division1049_verify as audit


def test_independent_covariance_and_residual_velocity():
    rng = np.random.default_rng(42)
    sd = rng.uniform(.1,1,size=(115,5))
    v = rng.normal(size=(115,4,2))
    for mode in m.FITS:
        np.testing.assert_allclose(audit.features(v,sd,mode),m.features(v,sd,mode),
                                   atol=1.e-12,rtol=0.)


def test_independent_displacement_direction_and_field_adjustment():
    rng = np.random.default_rng(19)
    seq = rng.normal(size=(79,5,4))
    field = rng.integers(0,5,len(seq))
    hour = rng.integers(1,5,len(seq))
    raw,sd = m.steps(seq)
    local = raw-m.drift(raw,field,hour)
    raw2,local2,sd2 = audit.observed(seq,field,hour)
    np.testing.assert_allclose(raw2,raw)
    np.testing.assert_allclose(local2,local)
    np.testing.assert_allclose(sd2,sd)


def test_independent_reselection_matches_brute_force():
    rng = np.random.default_rng(42)
    old = rng.random((3,150426))
    added = rng.random((3,148))
    chance = rng.random(3)
    weights = np.array([[1.,0.,0.],[.3,.5,.2]])
    table = audit.reduce(weights,old,added,chance)
    np.testing.assert_allclose(table[:,-8],(weights@np.column_stack((old,added))).min(1))
    np.testing.assert_allclose(table[:,-7],(weights@np.column_stack((old,added[:,:112]))).min(1))
    np.testing.assert_allclose(table[:,-2],(weights@added[:,[112,113,120]]).min(1))
