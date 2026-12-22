"""A literal tiny reference. No study data or project dependencies."""
from itertools import combinations
import numpy as np
import pytest
from scripts import repeat_viability_block_score as b


def brute(bank,x,y):
    # Explicit forecasts before projection. Include duplicates and preserve tie order.
    entries=list(bank)[:-1]
    raw={k:bank[k] for k in entries}
    for prefix,w in [('',.5),('25:',.25),('75:',.75)]:
        for i,j in combinations(entries,2):
            raw[prefix+i+'+'+j]=w*bank[i]+(1-w)*bank[j]
    caps=(np.max(x,axis=(1,2))==100)
    capped=(x>100).sum()==0 and (x==100).mean()>=.01
    loss={}
    for prefix in ['','projected_','screened_']:
        for name,forecast in raw.items():
            arr=forecast.copy()
            for row,flag in enumerate(caps):
                if prefix:
                    upper=100. if (flag if prefix=='projected_' else capped) else np.inf
                    arr[row]=np.clip(arr[row],0,upper)
            loss[prefix+name]=np.abs(arr-y).mean(axis=(1,2))
    loss['new']=np.abs(bank['new']-y).mean(axis=(1,2))
    return loss


def toy():
    rng=np.random.default_rng(42)
    x=rng.uniform(0,98,(12,2,3))
    x[0,0,0]=100.
    x[3,1,1]=115.
    y=rng.uniform(0,100,(12,3,3))
    bank={k:rng.uniform(-50,180,size=y.shape) for k in ['a','b','c','d','new']}
    bank['c']=bank['a'].copy()
    pairs=np.array(list('aaabbcdddeef'))
    drug=np.array([dict(zip('abcdef',combinations('0123',2)))[i] for i in pairs])
    drug[0]=drug[0,::-1]
    origins=np.array(list('xxyzyyzzyxzx'))
    return bank,x,y,pairs,drug,origins


def samples(pairs,drug,origin,draws,mode):
    """Literal product of multiplicities for each row and renormalization."""
    rng=np.random.default_rng(20261207)
    labels,code,count=np.unique(pairs,return_inverse=True,return_counts=True)
    codes=[code]
    if mode=='crossed':
        codes.extend([np.unique(origin,return_inverse=True)[1],np.searchsorted(np.unique(drug),drug)])
    elif mode=='historical':
        codes.extend([np.unique(origin,return_inverse=True)[1],np.arange(len(pairs))%3])
    weights=[]
    for start in range(0,draws,40):
        m=min(40,draws-start)
        arr=np.ones((m,len(pairs)))/count[code]
        for idx in codes:
            n=int(idx.max())+1
            sampled=rng.multinomial(n,[1/n]*n,size=m)[:,idx]
            arr*=sampled.prod(2) if idx.ndim==2 else sampled
        for row in arr:
            if row.sum()>0:
                weights.append(row/row.sum())
    return np.stack(weights)


def pair_average(loss,pairs,keep):
    return np.mean([loss[keep&(pairs==j)].mean(0) for j in np.unique(pairs[keep])],axis=0)


@pytest.mark.parametrize('mode',['pair','crossed','historical'])
def test_all_draws_omissions_and_bounds(mode):
    bank,x,y,pair,drug,origin=toy()
    wells=[[str(i%4),'edge' if i in (0,1,2,3,9) else str(i%4)] for i in range(len(x))]
    kw={'crossed':dict(origin=origin,drug=drug),
        'historical':dict(origin=origin,plate=np.arange(len(pair))%3),'pair':{}}[mode]
    subset=['screened_25:a+d','projected_a','a+b']
    info=b.score(bank,x,y,pair,mode=mode,protocol=317,draws=123,block=3,
                 subsets={'small':subset},contacts={'well':wells},**kw)
    truth=brute(bank,x,y)
    assert list(info['fixed'])==list(truth)[:-1]
    matrix=np.stack(list(truth.values()),1)
    point=pair_average(matrix,pair,np.ones(len(x),bool))
    boot=samples(pair,drug,origin,123,mode)@matrix
    assert len(boot)==info['valid']
    for name in info['fixed']:
        j=list(truth).index(name)
        record=info['fixed'][name]
        np.testing.assert_allclose(record['rival_loss'],point[j])
        np.testing.assert_allclose(record['lower_95'],np.quantile(boot[:,j]-boot[:,-1],.025))
    for group,names in [('field',list(truth)[:-1]),('small',subset)]:
        ids=[list(truth).index(k) for k in names]
        best=boot[:,ids].min(1)
        record=info['tests'][group]
        assert record['competitors']==len(ids)
        np.testing.assert_allclose(record['gain'],point[ids].min()-point[-1])
        for method,s in [('95',.025),('97_5',.0125),('99_375',.003125)]:
            for suffix,a in [('',best-boot[:,-1]),('_pct',100*(best-boot[:,-1])/best)]:
                np.testing.assert_allclose([record['lower'+suffix+'_'+method],record['upper'+suffix+'_'+method]],
                                           np.quantile(a,[s,1-s]),atol=1.e-11)
    lookup={'pair':[[k] for k in pair],'well':wells}
    if mode=='crossed':
        lookup.update(origin=[[s] for s in origin],drug=drug)
    for name,groups in lookup.items():
        for key in set(k for row in groups for k in row):
            keep=np.array([key not in row for row in groups])
            expected=pair_average(matrix,pair,keep)
            record=info['omissions'][name][str(key)]
            np.testing.assert_allclose(record['gain'],expected[:-1].min()-expected[-1],atol=1.e-11)


def test_all_six_pair_deletion_witnesses():
    bank,x,y,pair,drug,origin=toy()
    pair=np.repeat(np.arange(8),[2,1,1,2,1,2,2,1])
    truth=np.stack(list(brute(bank,x,y).values()),1)
    record=b.score(bank,x,y,pair,protocol=333,draws=100,max_drop=6,block=4)
    for k in range(7):
        values=np.stack([pair_average(truth,pair,~np.isin(pair,ids)) for ids in combinations(np.arange(8),k)])
        for m in (0,2,5):
            item=record['stress'][str(k)][str(m)]
            expected=((1-m/100)*values[:,:-1]-values[:,[-1]]).min()
            np.testing.assert_allclose(item['gain'],expected,atol=1.e-11)
            chosen=pair_average(truth,pair,~np.isin(pair.astype(str),item['dropped']))
            np.testing.assert_allclose((1-m/100)*chosen[:-1].min()-chosen[-1],expected,atol=1.e-11)


def test_zero_errors_ties_and_full_screen_scope():
    bank,x,y,pair,*_=toy()
    bank['a']=bank['c']=bank['new']=y
    record=b.score(bank,x,y,pair,protocol=338,draws=100,mask=np.arange(12)!=3)
    assert record['scope']==1. and record['tests']['field']['winner']=='a'
    assert record['tests']['field']['percent'] is None
    assert record['tests']['field']['lower_pct_95'] is None
    assert not record['tests']['field']['above_0']
    x[3]=90
    assert b.classify(x)==0.
    x[0]=97
    assert b.classify(x)==.5
    with pytest.raises(ValueError):
        b.score(bank,x,y,pair,protocol=338,mode='crossed',draws=5)
    y[0,0,0]=np.nan
    with pytest.raises(ValueError):
        b.score(bank,x,y,pair,protocol=338,draws=5)


def test_honest_tie_and_block_invariance():
    rng=np.random.default_rng(445)
    n=223
    x=rng.uniform(0,100,(n,2,3))
    y=np.zeros((n,3,3))
    own=rng.uniform(0,10,y.shape)
    pair=np.arange(n)
    bank={'a':own,'b':own.copy(),'c':own+2,'new':own.copy()}
    for k in (1,9):
        r=b.score(bank,x,y,pair,protocol=338,block=k,draws=80)
        z=r['tests']['field']
        assert z['winner']=='a' and z['gain']==0. and z['rank']==1
        assert z['lower_99_375']==0. and z['upper_99_375']==0.
        assert not z['above_0'] and not z['lower_97_5_above_0']
        assert all(v['gain']==0. for v in r['omissions']['pair'].values())


def test_held_subset_keeps_whole_screen_for_projection():
    bank,x,y,pair,*_=toy()
    # Full scope is inferred before an order-preserving selection.
    mask=np.arange(len(y))%2==0
    x[:]=80.
    x[0,0,0]=100.
    x[3,1,1]=101.
    test=b.score(bank,x,y,pair,protocol=338,mask=mask,draws=55)
    assert test['scope']==1.
    expected=brute(bank,x,y)
    for k,v in test['fixed'].items():
        np.testing.assert_allclose(v['rival_loss'],pair_average(expected[k],pair,mask))
