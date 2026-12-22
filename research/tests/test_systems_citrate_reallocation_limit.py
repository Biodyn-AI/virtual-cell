"""1018. Compare the closed-form directional limit with explicit movement choices."""
import itertools
import numpy as np

from scripts import systems_citrate_reallocation_limit as m


def test_all_sample_signs_against_piecewise_optima():
    errors = np.array([[.03,.04,-.07,0.,0.,0.],[-.05,.08,.04,-.07,0.,0.]])
    mass = np.array([.50,.50])
    start = np.full((2,6),1./6)
    for s in itertools.product((-1.,0.,1.),repeat=4):
        move = np.tile([*s,0.,0.],(2,1))
        expected = [m.optimum(e[None],np.array([h]),z[None],v,False)
                    for e,h,z,v in zip(errors,mass,start,move,strict=True)]
        np.testing.assert_allclose(m.sample_limit(errors,move),expected,atol=1.e-12)


def test_same_signs_allowing_different_sizes_can_improve():
    errors = np.array([[.08,-.08,0.,0.,0.,0.],[.02,-.02,0.,0.,0.,0.]])
    mass = np.array([.5,.5])
    start = np.full((2,6),1./6)
    move = -errors
    pooled = np.tile(move.mean(0),(2,1))
    found = m.limits(errors,mass,start,move,pooled)
    np.testing.assert_allclose(found,[0.,.05,0.,.03],atol=1.e-12)
    stopped = m.limits(errors,mass,start,move*1.e-12,pooled*1.e-12)
    np.testing.assert_allclose(stopped,[.05]*4,atol=1.e-12)
