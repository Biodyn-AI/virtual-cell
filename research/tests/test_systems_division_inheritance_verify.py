import numpy as np
from scripts import systems_division_inheritance as m
from scripts import systems_division_inheritance_verify as verify


def test_reconstruct_controls_with_absent_parents_and_ties():
    rng = np.random.default_rng(1030)
    raw = rng.exponential(size=(10,9,3,4))
    raw[[1,4,8]] = 0.
    p = rng.random(10)
    groups = [np.arange(5),np.arange(5,9),np.array([9])]
    for k in m.FITS:
        actual = verify.features(raw,p,groups,k)
        np.testing.assert_allclose(actual,m.design(raw,p,groups,k),rtol=0.,atol=1.e-12)


def test_timing_at_native_quarter_hour():
    obs = [(j,j,j,0,100.,2.) for j in range(80)]
    obs += [(80+k,100+k,k,0,110.,1.5) for k in range(10)]+[(80,90,4.,1.,100.,1.5)]
    edges = [(j,j+1) for j in range(79)]+[(79,100),(79,90)]+[(100+k,101+k) for k in range(9)]
    raw = m.trace(obs,edges,4,[108],np.array([[22,2,1]]))
    np.testing.assert_equal(raw[0,1:,0,0],[78,76,74,72,62,60,58,56])
    np.testing.assert_equal(raw[0,-1,:,0],[56,54,52])
