import numpy as np
from scripts import systems_division_axes_verify as v
from scripts import systems_division_axes as m


def test_replay_rectangles_and_ellipses_with_ties():
    rng = np.random.default_rng(16)
    raw = rng.normal(size=(11,5,5))
    raw[...,2] = rng.uniform(.1,10,size=(11,5))
    raw[...,3] = abs(raw[...,3])
    raw[0,:,3] = 0.
    raw[...,4] = raw[...,3]*np.cos(raw[...,4])
    raw[1,:,:2] = raw[0,:,:2]
    for site in ('Clemson20','Granada'):
        if site=='Granada':
            raw[...,4] = np.sign(raw[...,4])*raw[...,3]
        f,h = np.r_[np.zeros(10),1],np.ones(11)
        graphs = m.graphs(site,raw,f,h)
        assert v.check_graphs(site,dict(raw=raw,**graphs),f,h)<1.e-10


def test_design_rebuilds_every_control():
    rng = np.random.default_rng(151)
    x,p = rng.normal(size=(41,30)),rng.uniform(size=41)
    forward,z = rng.uniform(size=(41,10)),rng.uniform(-1,1,size=(41,4))
    q = rng.dirichlet(np.ones(6),size=41)
    inputs = x,p,forward,z,q
    graphs = {k:rng.normal(size=(41,4,6)) for k in m.GRAPHS}
    for mode in m.FITS:
        for site in ('Clemson10','Granada'):
            expected = m.design(site,inputs,graphs,mode)
            np.testing.assert_allclose(v.features(site,inputs,graphs,mode),expected,rtol=0.,atol=1.e-12)
