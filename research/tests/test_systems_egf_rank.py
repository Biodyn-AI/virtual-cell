import numpy as np
import pytest
import torch

from vhcell import systems_egf_rank as rank
from vhcell.systems_cis_dynamics import Inputs


def test_rank_observation_is_monotone_reversible_and_saturates():
    levels = torch.tensor([.01,.5,.99],dtype=torch.float64)
    shift = torch.ones_like(levels)*.4
    moved = rank.move(levels,shift)
    assert (moved>0).all() and (levels+moved<1.).all()
    assert moved[1]>moved[[0,2]].max()
    torch.testing.assert_close(rank.move(levels+moved,-shift),-moved)
    torch.testing.assert_close(rank.move(levels,shift*0),shift*0)


def test_reference_percentile_uses_half_of_ties_and_no_held_distribution():
    line = np.array([3.,1.,3.,5.,np.nan,3.,0.,99.,np.nan])
    train = np.arange(len(line))<5
    p = rank.positions(line,train)
    np.testing.assert_allclose(p,[.5,.125,.5,.875,.5,.5,.01,.99,.5])
    line[7] = .25
    np.testing.assert_array_equal(rank.positions(line,train)[:6],p[:6])


def test_nested_calibration_requires_exact_rows_and_disjoint_labels():
    folds = np.arange(16)%4
    y = np.arange(16)/100.
    ids = np.flatnonzero(folds!=0)
    parts = []
    for group in range(1,4):
        both = np.flatnonzero((folds==0)|(folds==group))
        keep = np.flatnonzero(folds==group)
        p = np.tile(y[both],(len(rank.BASE),1))
        p[:,folds[both]==0] = 100
        parts.append((group,both,p,keep,y[keep]))
    forecasts,truth = rank.align(0,folds,ids,parts)
    np.testing.assert_array_equal(truth,y[ids])
    np.testing.assert_array_equal(forecasts[0],truth)
    for wrong in (parts[:-1],parts+[parts[0]],[(1,*parts[0][1:3],np.array([0]),y[:1]),*parts[1:]]):
        with pytest.raises(ValueError):
            rank.align(0,folds,ids,wrong)


def test_rank_multitask_is_deterministic_and_forbids_observed_holdout():
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    n = 64
    def block(k):
        return rng.random((n,k))
    train = np.arange(n)<48
    y = rng.normal(0,.01,size=(n,11))
    y[~train] = np.nan
    y[5,3] = np.nan
    series = np.array([0]*5+[1,1,2,3,4,5])
    minutes = np.array([15,40,90,180,300,1440,2880,1440,120,240,120])
    inputs = Inputs(block(7),block(9),block(9),block(9),np.full(n,10.),np.full(n,240.),series,minutes)
    profiles = block(12),block(5)
    line = block(28)
    line[:2] = np.nan
    def predict():
        return rank.fit(inputs,profiles,line,0,y,train,seeds=(41,),epochs=1,trees=2)
    a = predict()
    assert a.shape==(len(rank.BASE),16,3) and np.isfinite(a).all()
    np.testing.assert_equal(a,predict())
    for col in (0,-1):
        y[-1,col] = .2
        with pytest.raises(ValueError):
            predict()
        y[-1,col] = np.nan
    y[4,10] = 3.
    with pytest.raises(ValueError):
        predict()


def test_single_extra_site_is_supported_and_cannot_change_existing_causal_clock():
    drive = torch.zeros(3,8,4)
    kernel = torch.ones(3,12,4)*.1
    ids = torch.tensor([0]*5+[1,1,2,3,4,5,6])
    start = rank.integrate(drive,kernel,ids)
    drive[:,7,0] = .4
    after = rank.integrate(drive,kernel,ids)
    torch.testing.assert_close(start[:,:-1],after[:,:-1])
    assert (after[:,-1]>start[:,-1]).all()
    kernel[:,-1,0] = 0.
    torch.testing.assert_close(start,rank.integrate(drive,kernel,ids))


def test_outcome_join_has_no_array_ratio_and_never_uses_held_rank():
    from scripts import systems_egf_rank as issue
    folds = np.arange(20)%4
    log2 = np.repeat(np.arange(17,dtype=float)[None],20,0)
    log2[folds==0] = np.nan
    train,test = np.flatnonzero(folds!=0),np.flatnonzero(folds==0)
    inputs = [dict(train=train,y=np.full(len(train),.1),test=test) for _ in range(3)]
    y = issue.join_labels(folds,'0',log2,inputs)
    np.testing.assert_equal(y[1,:8],[0,1,2,3,4,13,14,15])
    np.testing.assert_equal(y[train,8:],.1)
    assert np.isnan(y[test]).all()
    inputs[0]['train'] = np.roll(train,1)
    with pytest.raises(ValueError):
        issue.join_labels(folds,'0',log2,inputs)


def test_combination_has_seventeen_records_and_valid_limits():
    rng = np.random.default_rng(42)
    inner = rng.normal(0,.01,size=(len(rank.BASE),150))
    outer = rng.normal(0,4.,size=(len(rank.BASE),80))
    p,stats = rank.combine(inner,outer,inner.mean(0))
    assert p.shape==(17,80) and np.max(np.abs(p))<=1
    assert len(set(rank.NAMES))==17 and tuple(stats)==rank.STACKS
