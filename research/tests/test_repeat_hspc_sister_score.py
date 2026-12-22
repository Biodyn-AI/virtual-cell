import numpy as np
from repeat_hspc_sister_score import brier_bounds


def test_alias_sensitivity_uses_all_issued_clocks_before_observing_labels():
    from repeat_hspc_sister_score import distinct_field

    v=np.ones((4,8,4))*.5
    v[2,7,3]+=.00001
    v[3,1,1]+=.15
    assert distinct_field(v,1).tolist()==[False,True,True,True]


def test_paired_brier_bounds_cover_both_possible_unobserved_labels():
    p = np.array([[.8,.3],[.2,.6],[.4,.7]])
    true=np.array([1.,0.,0.])
    known=np.array([True,True,False])
    lo, hi=brier_bounds(p,true,known,0)
    for value in (0.,1.):
        true[-1]=value
        raw=(p-true[:,None])**2
        diff=raw-raw[:,[0]]
        assert (lo <= diff+1e-12).all() and (hi >= diff-1e-12).all()
