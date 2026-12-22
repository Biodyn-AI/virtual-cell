import numpy as np
from scripts import systems_division_robust_verify as v
from scripts import systems_division_robust as m


def test_point_gradient_matches_group_sufficient_statistics():
    rng = np.random.default_rng(998)
    f = rng.integers(10,size=150)
    h = rng.choice([24,26,38,40],size=150)
    features = rng.normal(size=(150,6))
    err = rng.normal(size=150)
    beta = .02*rng.normal(size=6)
    for mode in m.FITS:
        stats = m.summarize(features,err,f,h,mode)
        expected = m.objective(beta,[stats],mode)[1]-.1*beta
        point = v.gradient(features,err,f,h,beta,mode)
        np.testing.assert_allclose(point,expected,rtol=0.,atol=2.e-10)


def test_separate_design_rebuilds_every_control():
    rng = np.random.default_rng(811)
    x,p = rng.normal(size=(41,30)),rng.uniform(size=41)
    forward,z = rng.uniform(size=(41,10)),rng.uniform(-1,1,size=(41,4))
    q = rng.dirichlet(np.ones(6),size=41)
    for mode in m.FITS:
        expected = m.design(x,p,forward,z,q,mode)
        np.testing.assert_allclose(v.features(x,p,forward,z,q,mode),expected,rtol=0.,atol=1.e-12)
