import numpy as np
import pytest

from scripts.repeat_live_conflict import (resamples,threshold,paired_order,limits,challenge,
                                           validate_capacity,gram_blocks)


def test_tail_mass_and_exact_roster():
    for n,m,total,tail in [(6,462,46656,584),(7,1716,823543,10295),(275,16384,16384,205)]:
        draws,mass=resamples(n)
        assert draws.shape==(m,n) and mass.sum()==total
        assert threshold(total,80)==tail
        assert np.allclose(draws.sum(1),1.)
        assert np.allclose(np.average(draws,axis=0,weights=mass),1/n,atol=.0002)
    assert threshold(320,320)==1


def test_disjoint_occurrences_and_odd_remainder():
    capacity=np.array([3,5,1,1,1])
    order=np.array([0,2,4,3,1])
    pairs=list(paired_order(order,capacity))
    used=validate_capacity(pairs,capacity)
    assert used.sum()==10 and (capacity>=used).all()
    assert pairs[0]==(0,1,3)
    with pytest.raises(ValueError):
        validate_capacity([(1,1,3)],capacity)


def test_absolute_conflict_witness_and_no_conflict():
    a,b=np.diag([1.,4.]),np.diag([4.,1.])
    coeff,w,value=challenge(a,b,1.,1.)
    assert coeff==.5 and np.allclose(w,.5)
    assert abs(value+.25)<1.e-9
    assert challenge(a,a,1.,1.) is None


def test_ties_at_interval_boundary():
    low,high=limits(np.array([-1.,2.,3.]),np.array([1,38,1]),40)
    assert (low,high)==(-1.,2.)


def test_recover_all_historical_scores_including_nominee():
    p=np.array([[.4,.8,.2],[.6,.7,.9],[.7,.3,.2]])
    y=np.array([0.,1.,0.])
    groups=np.array([2,2,3])
    q=np.c_[p[:,:2],p[:,:2].mean(1),p[:,2]]
    loss=np.stack([((q-y[:,None])**2)[groups==k].mean(0) for k in (2,3)])
    g,h,gap=gram_blocks(p,y,groups,loss)
    assert g.shape==(2,3,3) and np.allclose(g,h) and gap<1.e-14
    loss[0,2]+=.01
    with pytest.raises(ValueError):
        gram_blocks(p,y,groups,loss)
