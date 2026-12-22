import numpy as np
from scipy.integrate import solve_ivp
from repeat_p21_paired_radiation_sheng import course


def test_original_delayed_hill_equation_against_independent_continuous_solver():
    p53=np.tile(90+60*np.sin(np.arange(1,23)/1.8),(2,1));initial=np.array([45.,120.]);params=(218.66,209.84,.27,0.,'basal')
    actual=course(p53,initial,params,1.4,48)
    t=np.arange(1,23);v=solve_ivp(lambda time,z:218.66*(s:=np.interp(time-1.4,t,p53[0]))**4/(209.84**4+s**4)-.27*z,(1.,22.),initial,t_eval=t,rtol=1e-10,atol=1e-10,max_step=.02)
    np.testing.assert_allclose(actual,v.y,rtol=4e-5,atol=5e-5)
