import numpy as np
import pytest
from scripts import systems_division_trajectories_tie as t


def test_exact_and_roundoff_ties():
    names=["one",t.ALIAS,"two"]
    ours=np.array([.125,.25])
    loss=np.c_[ours*.8,ours,ours*1.1]
    saved=dict(candidate=ours,labels=names,loss=loss)
    i,rank=t.tied(saved,dict(rank=2,ties=1))
    assert (i,rank)==(1,2)
    loss[:,1]-=1.e-16
    assert t.tied(saved,dict(rank=3,ties=0))==(1,2)
    with pytest.raises(AssertionError):
        t.tied(saved,dict(rank=2,ties=1))
    loss[:,1]-=.01
    with pytest.raises(AssertionError):
        t.tied(saved,dict(rank=3,ties=0))
