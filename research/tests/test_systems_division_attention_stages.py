import numpy as np
from scripts import systems_division_attention_stages as stage


def test_separation_and_alignment_sum_to_change_in_error():
    f = np.array([3,5,3])
    a = np.array([.5,.4,.7])
    y = np.array([0.,1.,0.])
    joint = np.array([.1,.2,.3])
    other = np.array([.8,.4,.1])
    out = stage.components(f,y,a,joint,other)
    np.testing.assert_allclose(out['alignment']+out['proximity'],out['gain'])
    for j,index in enumerate([3,5]):
        ix = f==index
        np.testing.assert_allclose(out['gain'][j],np.mean(((other-y)**2-(joint-y)**2)[ix]))
        np.testing.assert_allclose(out['separation'][j],np.mean((joint[ix]-other[ix])**2))


def test_returning_to_accurate_forecast_contributes_to_both_terms():
    values = stage.components(np.array([1]),np.array([1.]),np.array([.9]),np.array([.9]),np.array([.5]))
    np.testing.assert_allclose(values['alignment'],.08)
    np.testing.assert_allclose(values['proximity'],.16)
    np.testing.assert_allclose(values['gain'],.24)
