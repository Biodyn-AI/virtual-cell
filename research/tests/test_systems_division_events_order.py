from itertools import permutations
import numpy as np
from scripts import systems_division_events_order as d


def test_cross_probability_ties():
    y=np.array([1.,0.,1.,0.])
    score=np.array([.5,.5,.5,.7])
    levels=np.array([.6,.8,.2,.1])
    alternatives=[np.array([*p,.8]) for p in permutations([.1,.2,.6])]
    expected=np.mean([np.sum((v-y)**2) for v in alternatives])
    np.testing.assert_allclose(d.image(y,score,levels),[expected,0.])
    np.testing.assert_allclose(d.image(y,np.ones(4),levels)[1],.2)


def test_image_exchanges_sum_and_identical_order():
    y=np.tile([0,1,1,0,1],3).astype(float)
    f=np.repeat([1,2,3],5)
    h=np.tile([48,48,50,50,50],3)
    p=np.tile([.125,.875,.25,.5,.75],3)
    parts=d.partition(f,h,y,p,p**2)
    assert abs(parts["order"]["gain"])<1.e-14
    np.testing.assert_allclose(parts["distribution"]["gain"],np.mean((p**2-y)**2-(p-y)**2))
    parts=d.partition(f,h,y,p,1-p)
    assert abs(parts["distribution"]["gain"])<1.e-14
    assert parts["capture"]["gain"]>0


def test_bootstrap_no_events_suppresses_capture_bounds():
    f=np.array([1,1,2,2])
    h=np.array([48,48,48,48])
    y=np.array([0.,1.,0.,0.])
    p=np.array([.1,.2,.3,.4])
    parts=d.partition(f,h,y,p,1-p)
    assert parts["capture"]["undefined"]==1
    assert parts["capture"]["bounds"] is None
