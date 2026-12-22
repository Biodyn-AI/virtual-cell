"""1011. Verify signed, reversed, free-subset and unrestricted feasibility."""
import numpy as np
from scripts import systems_citrate_innovations_limit as m


def test_free_channels_cannot_change_active_prior():
    start = np.full((1,6),1/6)
    mass = np.array([.3])
    err = np.array([[.014,-.014,0.,0.,0.,0.]])
    free = np.arange(6)>1
    exact = -np.sign(err[0])
    bounds = m.limits(err,mass,start,free,np.zeros(6),exact)
    np.testing.assert_allclose(bounds,[.014,.014,.014,0.],atol=1.e-12)
    allfree = ~np.zeros(6,bool)
    np.testing.assert_allclose(m.limits(err,mass,start,allfree,exact,-exact),
                               [0.,.014,0.,.014],atol=1.e-12)
    np.testing.assert_allclose(m.limits(err,mass,start,allfree,exact*1.e-14,exact),
                               [.014,.014,0.,0.],atol=1.e-12)


def test_different_tumors_obey_joint_restrictions():
    mass = np.array([.3,.04])
    start = np.full((2,6),1/6)
    start[1,[1,5]] = [0.,1/3]
    err = np.zeros_like(start)
    err[0,:2] = [-.02,.02]
    allow = np.arange(6)<2
    exact = -np.sign(err[0])
    np.testing.assert_allclose(m.limits(err,mass,start,allow,exact,exact),np.full(4,.01),atol=1.e-12)
    start[1,:] = 1/6
    expect = .04*.02/.3/4*2
    np.testing.assert_allclose(m.limits(err,mass,start,allow,exact,exact),
                               [expect,.01,expect,expect],atol=1.e-12)
