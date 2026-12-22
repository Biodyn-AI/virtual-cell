import numpy as np
from repeat_p21_phase_occupancy import intervals, observation, phase_mass, projection


def test_equal_durations_have_known_balanced_growth_phase_fractions():
    rates,mass=phase_mass(np.ones((4,3)))
    assert np.isclose(rates,np.log(2)/3)
    expect=np.array([2**(-i/3)-2**(-(i+1)/3) for i in range(3)])
    np.testing.assert_allclose(mass,expect/expect.sum())


def test_tied_coordinates_share_their_full_mass_and_kernel_stays_finite():
    lo,hi=intervals(np.array([1.,0.,1.]),np.array([.25,.25,.5]))
    np.testing.assert_allclose(lo,[.25,0,.25]);np.testing.assert_allclose(hi,[1,.25,1])
    v=observation(np.array([[.4],[.9]]),lo,hi)
    np.testing.assert_allclose(v[:,0],v[:,2]);assert np.isfinite(v).all()


def test_completed_dna_has_the_same_observation_irrespective_of_numerical_overshoot():
    states=np.zeros((6,7));states[:,3]=[0.,0.,.5,.75,1.0001,1.002];states[:,5]=np.arange(6);states[:,6]=np.arange(6)
    x=np.array([[.3,.8,.2],[.6,.2,.4]]);m=[.3,.4,.3]
    pred=projection(x,states,m)
    states[-1,3]=1.01
    np.testing.assert_allclose(pred,projection(x,states,m))
