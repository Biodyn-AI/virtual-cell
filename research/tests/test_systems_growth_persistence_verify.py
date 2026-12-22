"""1019. Synthetic reviewer checks for study-level exclusions and replay."""
import numpy as np
from scripts import systems_growth_persistence as m
from scripts import systems_growth_persistence_verify as verify


def test_reviewer_treats_the_date_as_the_unit_and_removes_current_experiment():
    source = {'a':('old',2.,15.,-3.),'b':('old',0.,-15.,1.),'c':('other',9.,2.,3.),
              'd':('now',100.,200.,300.),'f':('other',340.,250.,800.)}
    u = verify.summarize(source,'f','now',np.array([3.,1.,-1.]))
    # Eligible date readings are [1,0,-1] and [9,2,3].
    np.testing.assert_array_equal(u,[-2.,0.,-2.,-4.,2.,1.])
    np.testing.assert_array_equal(verify.summarize({},'f','now',np.ones(3)),np.zeros(6))


def test_reviewer_matches_conditional_features_and_projection():
    rng = np.random.default_rng(16)
    n = 51
    w = rng.uniform(.25,1.5,size=41)
    w /= w.sum()
    s,h = rng.normal(100.,15.,(n,6)),rng.normal(3.,4.,(n,2,6))
    s[42,4] = s[42,1]
    h[:,:,4:] = np.abs(h[:,:,4:])
    h[::3,0] = 0.
    h[1::4,1] = 0.
    p = rng.normal(70.,4.,(n,10))
    z,ok = m.normalize(h),h[:,:,4]>0
    for mode in m.MODES:
        cov = m.scatter(z,w,ok,0 if mode=='normal' else 8)
        f = m.features(s,h,z,cov,mode)
        design,b = m.design(p,s,f,w,ok,mode)
        outputs = verify.rebuild(s,h,p,w,mode)
        for actual,expected in zip(outputs,(cov,b,design),strict=True):
            np.testing.assert_allclose(actual,expected,rtol=0.,atol=1.e-10)
