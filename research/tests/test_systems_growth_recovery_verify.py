"""Known-answer cases for the separate study 877 replay."""
import numpy as np
import pandas as pd
import pytest
from scripts import systems_growth_recovery_verify as v


def test_independent_aggregate():
    frame = pd.DataFrame(dict(pair=list('baabb'),line=list('xxyyx'),date=[1,1,1,2,2]))
    values = np.array([[1.,10.],[2.,20.],[4.,40.],[4.,40.],[7.,70.]])
    tags,w = v.deletions(frame,'date')
    np.testing.assert_allclose(w[0]@values,[3.5,35.])
    np.testing.assert_allclose(w[tags.index('date=2')]@values,[2.,20.])
    np.testing.assert_allclose(w[tags.index('line=y')]@values,[3.,30.])
    np.testing.assert_allclose(v.pair_average(values,frame.pair),[3.5,35.])
    test = np.vstack(list(v.sampling(frame,'date',80)))
    assert test.shape[1]==5 and 0<len(test)<=80
    np.testing.assert_allclose(test.sum(axis=1),1.,atol=2.e-7)


def test_methods():
    labels = ['a','b','c','d']
    names,columns = v.field(labels)
    assert names == ['a','b','c','a+b','a+c','b+c','d']
    assert columns == [(0,),(1,),(2,),(0,1),(0,2),(1,2),(3,)]
    with pytest.raises(ValueError):
        v.field(['a','b','a','c'])


def test_selection():
    losses = np.array([[2.,1.,0.],[8.,3.,1.]])
    actual = [[1.,1.,0.],[3.,3.,1.]]
    groups = [np.array([0,1]),np.array([1]),np.arange(3)]
    np.testing.assert_equal(v.minima(losses,groups),actual)


def test_sensitivity():
    z = v.descriptive(np.array([1.,-.01,1.e-12,.3,.2,.1]),3)
    assert z['gain']==1. and z['omissions_positive']==0 and z['omissions_tied']==1
    np.testing.assert_allclose(z['interval97_5'],[.1025,.2975])


def test_common_point_screen():
    assert v.common_points([3.,2.,1.,.5],[1.,4.,.1,.2],2.5,.2)==[2]
