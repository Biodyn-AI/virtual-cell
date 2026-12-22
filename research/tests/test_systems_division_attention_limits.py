import numpy as np
from scripts import systems_division_attention_limits as limits


def test_reversal_requires_different_mixtures():
    # The first column is perfect on the first stratum, the second on the next.
    x = np.array([[0.,1.],[1.,0.],[0.,1.],[1.,0.]])
    f = np.array([0,0,1,1])
    scenarios = np.eye(2)
    best = np.full(2,.125)
    for k,target in [(np.zeros(4,int),.125),(np.array([0,1,0,1]),-.125)]:
        w = limits.solve(x,f,k,scenarios,best)
        assert w['lower']<=target+1.e-10 and w['upper']>=target-1.e-10
        assert (w['lower']>0 if target>0 else w['upper']<0)
        limits.confirm(x,f,k,scenarios,best,w)


def test_separate_recordings_cannot_improve_two_perfect_leaders():
    x = np.array([[1.,0.],[0.,1.]])
    f = np.array([0,1])
    for k in (f,np.array([0,0])):
        w = limits.solve(x,f,k,np.eye(2),np.zeros(2))
        assert w['upper']>=0.
        limits.confirm(x,f,k,np.eye(2),np.zeros(2),w)


def test_membership_defined_before_excluding_interrupted_cells():
    p = np.array([.01,.07,.5])
    x = np.zeros((3,30))
    x[:,1] = [12,16,2]
    states = limits.strata(x,np.ones(3,int),p)
    assert states['relative'].tolist()==[False,False,True]
    assert states['age'].tolist()==[True,True,False]
    assert states['risk'].tolist()==[False,False,True]
