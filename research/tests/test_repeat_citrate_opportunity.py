"""Small known profiles with two tissue types and missing reference groups."""
import numpy as np
import pytest
from scripts import repeat_citrate_opportunity as study


def example():
    return (np.arange(24.).reshape(6,4)/24.,np.array([0,0,0,1,1,2]),
            np.array([True,False,True,True,True,False]))


def test_visible_differences_are_anchored_and_signed():
    features,d,k=example()
    probes=study.designs(features,d,k)
    assert len(probes)==13
    np.testing.assert_array_equal(probes['baseline'],features)
    np.testing.assert_array_equal(probes['role'][:,-1],k)
    root=np.sqrt(features[:,-2:])
    for name in ['deviation','mean_role','reference_role']:
        contrast=2*np.sqrt(probes[name][:,-2:])-1.
        for i in range(len(k)):
            take=d==d[i]
            if name=='reference_role' and np.any(~k[take]):
                take&=~k
            np.testing.assert_allclose(contrast[i],root[i]-root[take].mean(0),atol=1.e-12)
    for name,block in probes.items():
        if name.startswith('permuted'):
            for who in set(d):
                assert block[d==who,-1].sum()==k[d==who].sum()


def test_visibility_and_order():
    features,d,k=example()
    before=study.designs(features,d,k)
    features[3:]=.1
    after=study.designs(features,d,k)
    for name in before:
        np.testing.assert_array_equal(before[name][:3],after[name][:3])
    with pytest.raises(ValueError):
        study.designs(features,d,k[:-1])


def test_historical_pair_alignment_and_eligibility():
    ids=np.arange(4)
    d=np.array(['a','a','b','b'])
    x=np.arange(40.).reshape(4,10)/50.
    y=np.zeros((4,7))
    y[:,0]=x[:,9]
    y[:,1]=1.-y[:,0]
    y[0]=np.nan
    inputs=dict(x=x,ids=ids,donors=d,kind=np.array(['tumor','normal','tumor','normal']))
    observed=dict(ids=ids,truth=y)
    a,b,c,e,f=study.retained(inputs,observed)
    for actual,expected in zip((a,b,c,e,f),(x[1:],d[1:],y[1:],ids[1:],[False,True,False]),strict=True):
        np.testing.assert_array_equal(actual,expected)
    with pytest.raises(AssertionError):
        study.retained(inputs,dict(ids=ids[::-1],truth=y))


def test_donor_outcomes_excluded():
    features,d,k=example()
    calls=[]
    def solver(x,hidden,templates,mass,donors,held,*,h):
        known=hidden[~held]
        assert set(donors[~held]).isdisjoint(donors[held]) and h==.06
        calls.append(hidden[held].copy())
        return np.tile(known.mean(0),(held.sum(),1)),dict(stationarity=0.)
    y=np.eye(6)
    forecast,gradient=study.held_out(solver,features,np.zeros((6,2,6)),d,y,np.full(6,.5))
    assert gradient==0. and len(calls)==6 and np.isnan(calls[0]).all() and np.isfinite(calls[1]).all()
    for i in range(len(y)):
        np.testing.assert_allclose(forecast[i],.5*y[d!=d[i]].mean(0))
