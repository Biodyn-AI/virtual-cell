import numpy as np
from repeat_p53_ncs_stochastic_readout import rk4, native_reference


def test_event_solver_respects_piecewise_breaks_for_two_distinct_realizations():
    initial=np.array([[0,.19,.16,.32,.12,.05],[0,.18,.12,.29,.08,.04]])
    histories=[np.array([[0,1.],[.032,3.],[.11,4.],[1,1.]]),np.array([[0,2.],[.037,8.],[.105,5.],[1,2.]])]
    clock=np.arange(13)/60
    forecast=rk4(initial,histories,clock,1/180)
    for i,events in enumerate(histories):
        expected=native_reference(initial[i],events,clock)
        assert np.allclose(forecast[i],expected,atol=2e-7)
