"""Small direct checks for the historical conditional transfer predictor."""
import numpy as np
import pandas as pd
import pytest
from scripts import repeat_nci_analog as a


def record(i,line,left,right,y,exp,first=81.,second=92.):
    return dict(center=i,first=left,second=right,pair='/'.join(sorted((left,right))),
                line=line,experiment=exp,plate=str(i),a1=first,b1=second,
                a0=first+4,a2=first-3,b0=second+2,b2=second-7,
                dose_a=-6.,dose_b=-5.,lot_a='a',lot_b='b',response=y)


def example():
    rows=[]
    for i,line in enumerate('ABCDE'):
        for j,(left,right) in enumerate([('1','2'),('1','3'),('3','4'),('5','6'),('2','7')]):
            if i==0 and j==0:
                continue
            rows.append(record(10*i+j,line,left,right,50+i**2+3*j,'e'+str(j),80+4*i+j,90-i-j))
    q=pd.DataFrame([record(100,'A','1','2',np.nan,'e0')]).drop(columns='response')
    return pd.DataFrame(rows),q


def test_exclude_focal_agents_and_direct_gram():
    m=np.arange(20,dtype=float).reshape(4,5)+1.
    m[2]=0
    pairs=[('1','2'),('1','3'),('2','4'),('3','4'),('5','6')]
    got=a.Kernel(m,pairs).gram('1','2')
    expected=m[:,3:]@m[:,3:].T
    scale=np.sqrt(np.diag(expected));scale[2]=1.
    np.testing.assert_allclose(got,expected/np.outer(scale,scale),atol=1.e-12)
    np.testing.assert_array_equal(got,got.T)


def test_no_self_and_no_physical_overlap():
    t,q=example()
    for key,value in [('line','B'),('center',10),('plate','10')]:
        with pytest.raises(ValueError):
            a.features(t,q.assign(**{key:value}))
    with pytest.raises(ValueError):
        a.features(t,q.assign(response=0.))
    with pytest.raises(ValueError):
        a.features(t.assign(response=np.inf),q)


def test_peer_transfer_direct_solve_and_reversal():
    t,q=example()
    f=a.features(t,q)
    assert f['peer'].shape==(1,7)
    assert f['peer'][0,0]==56.5 and f['peer'][0,4]==4.
    assert f['peer'][0,5]==0.
    assert f['history'].shape==(1,2)
    assert f['kernel'].shape==(1,5,2)
    # After excluding both focal drugs there are exactly two columns of growth.
    raw=np.array([[56+i*i,59+i*i] for i in range(5)],float)
    raw-=np.median(raw,axis=0)
    normalized=np.divide(raw,np.linalg.norm(raw,axis=1,keepdims=True),
                         out=np.zeros_like(raw),where=np.linalg.norm(raw,axis=1,keepdims=True)>0)
    kernel=normalized@normalized.T
    estimate=kernel[0,1:]@np.linalg.solve(np.eye(4)+kernel[1:,1:],np.array([51,54,59,66])-56.5)
    np.testing.assert_allclose(f['kernel'][0,2,0],estimate,atol=1.e-9)
    flip=q.rename(columns={one:two for p in [('first','second'),('dose_a','dose_b'),('lot_a','lot_b'),
                                            ('a0','b0'),('a1','b1'),('a2','b2')] for one,two in (p,p[::-1])})
    g=a.features(t,flip)
    for k in ('peer','kernel'):
        np.testing.assert_allclose(f[k],g[k],atol=1.e-9)
    np.testing.assert_allclose(f['history'],g['history'][:,::-1])
    # Additional copies of a physical condition on other plates do not create a new line.
    dup=pd.concat([t,t.iloc[[4]].assign(center=101,plate='101')],ignore_index=True)
    for k,v in a.features(dup,q).items():
        np.testing.assert_allclose(f[k],v,atol=1.e-9)


def test_lot_and_dose_fallback():
    t,q=example()
    assert a.features(t,q.assign(lot_a='new'))['peer'][0,4]==4
    other=t.copy()
    other.loc[other.line=='B','lot_a']='new'
    assert a.features(other,q.assign(lot_a='new'))['peer'][0,4]==1
    f=a.features(t,q.assign(dose_a=-7.))
    assert not np.any(f['peer']) and not np.any(f['kernel'])


def test_correction_invariance_and_optimization():
    rng=np.random.default_rng(349)
    n=72
    mono=rng.normal(100.,15.,size=(n,2,3))
    mono[0,:,1]=120.
    info={'peer':rng.normal(size=(n,7)),'kernel':rng.normal(size=(n,5,2)),
          'history':rng.normal(size=(n,2))}
    info['peer'][:,4]=12
    models={k:rng.uniform(40.,100.,size=n) for k in
            ('nci','neural_nci','neural_direct','mean_boosting','mean_neural','common_stack')}
    weights=a.weights(np.array(['a']*12+['b']*60))
    assert np.isclose(weights[:12].sum(),.5)
    for arm in a.ARMS:
        b,x=a.design(mono,models,info,arm)
        swapped=dict(info,history=info['history'][:,::-1])
        c,z=a.design(mono[:,::-1],models,swapped,arm)
        np.testing.assert_allclose(x,z)
        np.testing.assert_allclose(b,c)
    y=rng.normal(size=n)
    coef,gap=a.fit(x,y,weights)
    assert gap<1.e-6
    residue=x@coef-y
    assert np.linalg.norm(x.T@(weights*residue/np.hypot(4.,residue))+.005*coef)<1.e-6
