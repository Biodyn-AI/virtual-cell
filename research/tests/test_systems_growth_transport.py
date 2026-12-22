"""Tests for 880. Keep receiving observations out of all training responses."""
import numpy as np
import pytest
import torch

from scripts import systems_growth_transport as growth


def test_identical_pair_has_one_fold_across_sites_and_phases():
    keys = ['1/3','5/8','1/3','5/8','2/4']
    got = growth.folds(keys)
    assert got[0]==got[2] and got[1]==got[3]
    assert np.all((0<=got)&(got<5))
    np.testing.assert_array_equal(got,growth.folds(keys[::-1])[::-1])


def test_class_and_site_weights_are_balanced():
    group = np.array([3,3,2,1,1,0])
    actual = growth.balance(np.array([1.,2.,4.,5.,1.,3.]),group,4)
    np.testing.assert_allclose(actual,np.array([1/3,2/3,1,5/6,1/6,1])/4)
    with pytest.raises(ValueError):
        growth.balance(np.ones(2),np.zeros(2,dtype=int),2)


def test_tilt_clips_and_preserves_laboratory_weight():
    site = np.repeat([0,1],2)
    w = np.array([.25,.25,.1,.4])
    tilted = growth.tilt(w,site,np.array([0.,1.,.8,.5]))
    np.testing.assert_allclose(tilted,np.array([1/34,16/34,1/6,1/3]))
    with pytest.raises(ValueError):
        growth.tilt(w,site,np.array([.1,.2,1.1,.3]))


def test_quantiles_and_pinball_are_ordered():
    raw = torch.tensor([[2.,-3.,-4.],[-1.,2.,1.]])
    low,mid,high = growth.quartiles(raw)
    assert torch.all((low<mid)&(mid<high))
    assert growth.pinball(torch.tensor([2.,-4.]),.25).item()==1.75


def test_assignment_blend_and_duplicate_rejection():
    a,b,u,m,f,k = np.arange(24.).reshape(6,4)
    s = np.array([True,False,True,False])
    v = growth.combine(a,b,u,m,s,f,k)
    np.testing.assert_array_equal(v[:,2],[0.,5.,2.,7.])
    np.testing.assert_array_equal(v[:,4],[4.,1.,6.,3.])
    np.testing.assert_allclose(v[:,-1],.65*v[:,2]+.2*f+.15*k)
    growth.unique(np.eye(4))
    for duplicate in [a,(a+b)/2]:
        with pytest.raises(ValueError):
            growth.unique(np.column_stack([a,b,u,duplicate]))


def test_small_fit_is_repeatable():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(40,88))
    def fit():
        return growth.train(x,x[:,0],np.full(40,.025),x[:7],True,8800,
                            steps=5,tail=3,every=1,batch=10)
    first,second = fit(),fit()
    assert first.shape==(7,) and np.isfinite(first).all()
    np.testing.assert_array_equal(first,second)
