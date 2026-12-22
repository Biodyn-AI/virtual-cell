import numpy as np
from repeat_p21_lang_projection import cycle_markers, native_projection


def test_cycle_anchors_follow_the_same_downstroke_in_each_period():
    x=np.arange(7000)
    # One period is 1,000 minutes, with a steep drop halfway through and a unique smooth peak.
    b=2+np.cos(2*np.pi*(x-300)/1000)
    x1,x2=cycle_markers(b)
    assert x2-x1==1000 and 300 < x1%1000 < 700


def test_empirical_p21_orientation_is_preserved_in_nested_logical_dna_observation():
    age=np.linspace(0,1,100,endpoint=False);x=np.array([[.15,.2,.3],[.85,.9,.3]])
    raw=native_projection(x,age,age,False,[7.8,7.6,3.8])
    assert raw[0] < raw[1]
