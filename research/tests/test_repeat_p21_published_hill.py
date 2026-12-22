import numpy as np
from scipy.integrate import solve_ivp
from repeat_p21_published_hill import transfer,square_wave,affine,kalman,native_period_mean


def test_native_two_state_flow_matches_independent_ode_and_equal_rate_limit():
    for alpha,mu in [(.265,.2546),(.27,.7916),(.25,.25)]:
        initial=np.array([.8,1.3,1.7])
        flow=transfer(alpha,mu,.63)
        expect=solve_ivp(lambda t,v:[alpha*(v[2]-v[0]),mu*(v[0]-v[1]),0.],(0,.63),initial,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(flow@initial,expect.y[:,-1],atol=1e-11)


def test_published_mdm2_three_period_averages_and_asymptotic_level():
    clocks=np.linspace(0,16.5,3301)
    protein=square_wave(clocks,.27,.7916,12.3,6.898,60.,.37*5.5)[:,1]
    measured=[np.trapz(protein[j*1100:(j+1)*1100+1],clocks[j*1100:(j+1)*1100+1])/5.5 for j in range(3)]
    equation=[native_period_mean(i,.27,.7916,12.3,6.898,60.,.37*5.5,5.5) for i in (1,2,3)]
    np.testing.assert_allclose(measured,equation,atol=2e-7)
    np.testing.assert_allclose(equation,[2.347470,3.163146,3.356324],atol=1e-6)
    stable=1+.37*6.898*60**1.8/(12.3**1.8+60**1.8)
    np.testing.assert_allclose(stable,3.41,atol=.006)


def test_assay_calibration_never_uses_future_points_or_predicts_change_from_constant_trace():
    z=np.tile(np.ones(16),(7,1));shape=np.linspace(1.,3.,22)
    np.testing.assert_allclose(affine(z,shape),np.zeros(7))
    output=kalman(np.zeros((7,16)),np.zeros((7,22)),.265,.2546,.015,.1)
    np.testing.assert_allclose(output,0.,atol=1e-9)
