"""Synthetic error accounting and explicit chromosome resampling for study 847."""
from copy import deepcopy

import numpy as np
import pytest

from scripts import systems_polysome_allocation as calc


def test_two_orders_and_cancellation():
    u = np.array([3.,3.,3.,0.,-1.,0.])
    v = np.array([1.,-1.,-3.,2.,2.,0.])
    actual = calc.terms(u,v)
    for i,(a,b) in enumerate(zip(u,v,strict=True)):
        paths = [[abs(a),abs(a+b)-abs(a)],[abs(a+b)-abs(b),abs(b)]]
        np.testing.assert_array_equal(actual[i,3:5],np.mean(paths,axis=0))
        assert actual[i,0]==abs(a+b)
    np.testing.assert_array_equal(actual[:,5],[0.,2.,6.,0.,2.,0.])
    np.testing.assert_array_equal(actual[:,6],abs(u)-abs(v))
    with pytest.raises(ValueError):
        calc.terms(u[:-1],v)


def artificial(r,q):
    rng = np.random.default_rng(216+r)
    chrom = np.array(['B','D','C','A','A','C','A','X']*4)
    raw = rng.integers(1,40,(len(chrom),2,2,r)).astype(float)
    raw[0] = 0.
    labels = ['zero','fraction_calibration','coupled_count','coupling_off']
    p = rng.normal(size=(len(raw),r,len(labels)))
    p[:,:,0] = 0.
    groups = calc.audit.folds(chrom)
    means = np.empty((len(raw),r,2))
    for k in range(4):
        hold = groups==k
        med = np.nanmedian(np.where(raw[~hold]>0,raw[~hold],np.nan),axis=0)
        levels = np.log2(1+raw[hold]/(q*med))
        delta = levels[:,1]-levels[:,0]
        for j in range(r):
            means[hold,j] = np.delete(delta,j,axis=2).mean(2)
    losses = np.abs(p-means[:,:,1,None])
    sums = np.stack([losses[chrom==c].sum(0) for c in sorted(set(chrom))],axis=1)
    saved = dict(chromosomes=sorted(set(chrom)),rotation_sums=sums.tolist(),
                 mae=dict(zip(labels,losses.mean((0,1)).tolist(),strict=True)))
    return raw,p,labels,saved,chrom,means


@pytest.mark.parametrize('r',[2,3,5])
@pytest.mark.parametrize('q',[.1,1.])
def test_component_statistics_and_paired_draws(r,q):
    raw,p,labels,saved,chrom,truth = artificial(r,q)
    output = calc.panel(raw,p,labels,saved,chrom,q,draws=149)
    anchor = p[:,:,3]
    u = anchor-truth[:,:,0]
    v = p[:,:,1]-anchor-(truth[:,:,1]-truth[:,:,0])
    joint = abs(p[:,:,1]-truth[:,:,1])
    allocation = (abs(u)+joint-abs(v))/2
    own = output['models']['fraction_calibration']
    assert own['input_mae']['estimate']==pytest.approx(abs(u).mean())
    assert own['redistribution_mae']['estimate']==pytest.approx(abs(v).mean())
    assert own['input_share']['estimate']==pytest.approx(allocation.mean()/joint.mean())
    assert output['rival_minus_nominee']['coupled_count']['input_mae']['estimate']==0.
    keys = sorted(set(chrom))
    rng = np.random.default_rng(847)
    gains = abs(truth[:,:,1])-joint
    differences,shares = [],[]
    for w in rng.multinomial(len(keys),[1./len(keys)]*len(keys),size=149):
        select = np.concatenate([np.flatnonzero(chrom==c) for c,n in zip(keys,w) for _ in range(n)])
        differences.append(gains[select].mean())
        shares.append(allocation[select].sum()/joint[select].sum())
    for record,expected in [(output['rival_minus_nominee']['zero']['polysome_mae'],differences),
                            (own['input_share'],shares)]:
        np.testing.assert_allclose([record['lower'],record['upper']],np.quantile(expected,[.00625,.99375]))


def test_zero_denominator_and_changed_score():
    assert calc.summary(np.array([np.nan,1.,2.]))==dict(estimate=None,lower=None,upper=None)
    assert calc.summary(np.array([.5,1.,np.nan]))==dict(estimate=.5,lower=None,upper=None)
    raw,p,labels,saved,chrom,_ = artificial(3,.1)
    for bad in ('rotation_sums','mae'):
        altered = deepcopy(saved)
        if bad=='mae':
            altered[bad]['fraction_calibration'] += 1
        else:
            altered[bad][0][0][2] += 1
        with pytest.raises(ValueError):
            calc.panel(raw,p,labels,altered,chrom,.1,draws=21)


def test_full_schedule_perfect_anchor_and_zero_outcomes():
    labels=['zero','coupled_count','coupling_off','fraction_calibration']
    raw=np.ones((120,2,2,5))
    chrom=np.array([str(1+i%24) for i in range(len(raw))])
    p=np.zeros((120,5,4))
    p[:,:,2]=2.  # Equal and opposite component errors cancel to zero joint error.
    saved=dict(chromosomes=sorted(set(chrom)),rotation_sums=np.zeros((5,24,4)),
               mae=dict.fromkeys(labels,0.))
    out=calc.panel(raw,p,labels,saved,chrom,.1)
    own=out['models']['fraction_calibration']
    assert own['cancellation']==dict(estimate=4.,lower=4.,upper=4.)
    assert own['input_share']==dict(estimate=None,lower=None,upper=None)
    assert own['allocated_input']==dict(estimate=0.,lower=0.,upper=0.)
    assert own['allocated_redistribution']==own['allocated_input']
    assert out['rival_minus_nominee']['zero']['input_mae']['upper']==-2.
