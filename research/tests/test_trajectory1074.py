import numpy as np
import pytest
from scripts import trajectory1074 as audit


def test_label_alignment_and_person_program_weights():
    # The larger first Weizmann assay cannot outweigh the second.
    a = (['X','MT'],np.array([[2,1]]),np.array([[[4,2],[5,1]]]))
    b = (['Y','X'],np.array([[0,10],[1,1]]),np.array([[[0,0],[20,10]],[[4,2],[2,2]]]))
    axis,counts,errors = audit.align([a,b])
    assert axis==['MT','X','Y']
    np.testing.assert_array_equal(counts,[[1,2,0],[0,10,0],[0,1,1]])
    raw,ratio = audit.aggregate(np.array([[1,1,1],[0,1,1]]),counts,errors,1)
    np.testing.assert_allclose(raw[:,0],[2.75,2.25])
    np.testing.assert_allclose(ratio[:,0],[(3+2.5/1.5)/2,(2+2.5/1.5)/2])
    np.testing.assert_array_equal(ratio[:,1],1.)


def test_one_shared_rival_reselected_only_after_averaging():
    n = np.ones((3,2))
    t = np.array([[[2,1,5,1],[2,1,5,1]],[[2,4,0,1],[2,5,1,1]],[[2,4,0,1],[2,5,1,1]]])
    w = np.array([[1,1],[1,0],[0,1]])
    raw,ratio = audit.aggregate(w,n,t,3)
    np.testing.assert_array_equal(raw,ratio)
    np.testing.assert_array_equal(raw[0],[2,2.75,2.75,1])
    # Using separate best rivals instead would give a loss of 0.75.
    rival,winner = audit.best(raw[:,:3])
    np.testing.assert_array_equal(rival,[2.75,2.5,3.])
    np.testing.assert_array_equal(winner,[1,1,1])


def test_reselection_and_replay_on_nonidentical_axes():
    a = (['X','MT'],np.array([[1,2]]),np.array([[[2,1,4],[2,3,1]]]))
    b = (['Y','X'],np.array([[1,1],[2,1]]),np.array([[[2,2,1],[5,1,4]],[[3,2,1],[1,2,3]]]))
    axis,n,t = audit.align([a,b])
    w = audit.schedule(len(axis),16)
    # A three-label toy sample can draw only a missing label. Never score that case.
    with pytest.raises(AssertionError):
        audit.aggregate(w,n,t,1)
    w = w[(w@n.T>0).all(1)]
    raw,ratio = audit.aggregate(w,n,t,1)
    assert audit.replay([a,b],axis,w,raw,ratio,1)<1.e-12
    _,winner = audit.best(ratio)
    assert set(winner)=={1,2}


def test_report_keeps_fixed_and_reselected_margins_distinct():
    x = np.array([[2.,1.,3.,5.],[4.,5.,3.,2.],[1.,2.,3.,4.],[1.,3.,4.,.5]])
    r = audit.report(x,['1067.linked',*audit.FIXED],['X'])
    assert r['rank']==2 and r['groups']['shared']['omissions']==[-2.]
    assert r['groups']['1065.calibrated']['omissions']==[1.]
    assert r['wins']=={'1065.calibrated':1,'1067.sign':1}
