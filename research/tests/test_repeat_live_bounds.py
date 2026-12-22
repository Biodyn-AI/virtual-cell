"""Direct complete-grid checks of the historical division error limits."""
from itertools import product
import numpy as np
import pytest
from scripts.repeat_live_bounds import (CASES,assignment,oracles,enumerate_six,
                                        multiplicities,early_bound,limits)


@pytest.mark.parametrize('free',[False,True])
def test_literal_grid_and_bounds(free):
    grid=np.array(list(product(np.arange(11)/10,repeat=4)))
    for b in [np.array([.1,.2,.3,.5]),np.array([.0,.0,1.,1.]),
              np.array([.2]*4),np.array([.8,.9,.9,.9])]:
        valid=grid[np.sum(grid*grid,axis=1)<=b@b+1.e-12]
        if not free:valid=valid[np.abs(valid.sum(1)-b.sum())<=1.e-12]
        for y in np.array(list(product([0,1],repeat=4))):
            q=assignment(b,y,free)
            assert np.min(q)>=0 and np.max(q)<=1
            if not free:assert abs(q.sum()-b.sum())<1.e-12
            assert q@q<=b@b+1.e-12
            assert np.sum((q-y)**2)<=np.min(np.sum((valid-y)**2,axis=1))+1.e-12
            np.testing.assert_allclose(assignment(b[::-1],y[::-1],free),q[::-1])


def test_strict_bound_and_floor_inclusivity():
    b=np.array([.02,.03,.19,.2,.4,.15])
    y=np.array([1,0,1,1,0,0])
    support=np.array([1,1,1,1,1,0],bool)
    ids=np.ones(len(b),int)
    table=oracles(b,y,support,ids,ids)
    assert CASES==('down','middle','free_total','lower_floor','both','original')
    q={name:table[:,i] for i,name in enumerate(CASES)}
    np.testing.assert_allclose(q['down'],[.02,0,.19,.2,.4,0])
    for name in CASES[1:5]:np.testing.assert_array_equal(q[name][3:],b[3:])
    assert q['free_total'][1]==0 and q['middle'][0]==.02 and q['lower_floor'][0]>.02
    assert q['original'][4]<.4 and q['original'][5]==.15
    with pytest.raises(ValueError):oracles(b,2*y,support,ids,ids)


def test_separated_images_order_and_empty_groups():
    b=np.array([.4,.01,.05,.22,.11,.13])
    y=np.array([1,1,0,1,0,1])
    s=np.ones(len(b),bool)
    f=np.array([0,0,1,1,2,2])
    h=np.array([36,38,36,38,36,36])
    q=oracles(b,y,s,f,h)
    np.testing.assert_allclose(q[:4,1],b[:4])
    order=np.array([2,4,0,3,1,5])
    np.testing.assert_allclose(oracles(*(x[order] for x in (b,y,s,f,h))),q[order])
    q0=oracles(b,y,~s,f,h)
    np.testing.assert_array_equal(q0[:,1:],np.repeat(b[:,None],5,axis=1))


def test_ordered_draws_and_inverted_cdf():
    indices=enumerate_six()
    assert indices.shape==(46656,6)
    assert len(np.unique(indices,axis=0))==46656
    w,n=multiplicities(6)
    assert len(n)==462 and sum(n)==46656 and n.max()==720
    draws=indices.mean(1)
    for level in (.95,.975,.99375):
        gold=np.quantile(draws,[(1-level)/2,(1+level)/2],method='inverted_cdf')
        np.testing.assert_allclose(limits(w@np.arange(6),n,level),gold)
    assert sum(multiplicities(7)[1])==7**7
    assert len(multiplicities(275)[1])==16384
    with pytest.raises(ValueError):multiplicities(5)


def test_lower_bound_on_split_counts_and_motion_room():
    b=np.array([.12,.01,.18,.19,.2,.02,.08,.07,.07])
    y=np.array([1.,0.,0.,0.,0.,1.,0.,0.,0.])
    f=np.repeat(np.arange(3),3)
    h=np.ones(9)
    loss=np.mean((b-y).reshape(3,3)**2,axis=1)
    counts,exposure,down,middle=early_bound(b,np.ones(9,bool),f,h,loss,2)
    np.testing.assert_array_equal(counts,[1,1,0])
    np.testing.assert_allclose(exposure,[.12,.02,0.],atol=1.e-12)
    np.testing.assert_allclose(middle,[((.06**2)/2+4*np.sqrt(.06**2/2))/3,0.,(.01**2*2/3)/3])
    np.testing.assert_allclose(down,np.mean(np.where(b<.2,b**2,0.).reshape(3,3),axis=1))
    with pytest.raises(ValueError):early_bound(b,np.ones(9,bool),f,h,loss,4)


def test_nonnegative_flags_for_exact_ties():
    x=np.array([0.,-1.,2.])
    assert limits(x,np.array([1,1,98]),.975)[0]==0.
