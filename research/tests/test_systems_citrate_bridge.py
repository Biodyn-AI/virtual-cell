"""Small direct calculations for the historical two-loss model in study 1032."""
from itertools import product
from math import comb
import numpy as np
import pytest
from scripts import systems_citrate_bridge as m


def naive_path(bank,uniform):
    # All placements at fixed k. The removed labels are the first two bits.
    out=np.zeros((6,6,5))
    for k in range(1,7):
        states=[bits for bits in product([0,1],repeat=6) if sum(bits)==k]
        weight=[]
        for bits in states:
            i,j=sum(bits[:4]),sum(bits[4:])
            weight.append(bank[i,j]/(comb(4,i)*comb(2,j)))
        if uniform or sum(weight)==0:
            p=np.full(len(weight),1./len(weight))
        else:
            p=.98*np.asarray(weight)/sum(weight)+.02/len(weight)
        for bits,prob in zip(states,p,strict=True):
            out[k-1,k-bits[0],k-bits[0]-bits[1]]+=prob
    return out


def test_two_losses_cover_exact_binary_placements_and_unsupported_counts():
    rng=np.random.default_rng(42)
    prior=rng.random((4,5,3))
    prior[0]=0.
    prior[0,0,0]=1.
    prior[1]=0.
    prior[1,0,2]=1.
    prior/=prior.sum((1,2),keepdims=True)
    for uniform in (False,True):
        T=m.pathlaw(prior,uniform)
        assert T.shape==(4,6,6,5) and T.min()>=0
        np.testing.assert_allclose(T.sum((2,3)),1.)
        np.testing.assert_allclose(T[:,5,5,4],1.)
        for t,q in zip(T,prior,strict=True):
            np.testing.assert_allclose(t,naive_path(q,uniform),atol=1.e-14)
    # The two incoming labels survive both removals unless the smoothing component acts.
    assert m.pathlaw(prior,False)[1,1,2,2]>.98


def test_moments_by_full_state_enumeration():
    q=np.arange(1.,16.).reshape(5,3)/120.
    a=np.array([.5,.4,.06,.02,.02,0.])
    p=.98*a+.02/6.
    law=naive_path(q,False)
    means,cross,cov=m.moments(law[None],a[None])
    pj=np.einsum('k,kij->i',p,law)
    pl=np.einsum('k,kij->j',p,law)
    theta=np.r_[pj[1:]/(1.-pj[0]),pl[1:]/(1.-pl[0])]
    covar=np.zeros((9,9))
    dual=np.zeros((6,9))
    for k,j,l in np.ndindex(law.shape):
        gap=np.r_[(np.eye(6)[j,1:]-theta[:5]*(j>0))/(1.-pj[0]),
                  (np.eye(5)[l,1:]-theta[5:]*(l>0))/(1.-pl[0])]
        covar+=p[k]*law[k,j,l]*np.outer(gap,gap)
        dual+=p[k]*law[k,j,l]*np.outer(np.eye(6)[k]-p,gap)
    np.testing.assert_allclose(means[0],theta,atol=1.e-14)
    np.testing.assert_allclose(cross[0],dual,atol=1.e-14)
    np.testing.assert_allclose(cov[0],covar,atol=1.e-14)
    assert np.abs(cov[0,:5,5:]).max()>.01
    assert np.linalg.eigvalsh(cov[0]).min()>-1.e-12


def synthetic(n=10):
    rng=np.random.default_rng(867)
    d=np.repeat(np.arange(n//2),2)
    k=n+len(np.unique(d))
    spectra=[rng.dirichlet(np.ones(length),k) for length in (4,5,6,4,5,6,4,5,6)]
    raw=np.column_stack([*spectra[:2],np.full(k,.8),*spectra[2:]])
    ref=rng.dirichlet(np.ones(6),k-n)*.2
    x=dict(companions=spectra,known=ref,key=d,raw=raw)
    return d,x,rng.dirichlet(np.ones(6),n),rng.dirichlet(np.ones(6),n)


def test_missing_succinate_and_observation_rules():
    d,x,a,y=synthetic()
    x['companions'][7][0]=np.eye(5)[0]
    x['companions'][1][1]=np.eye(5)[0]
    x['companions'][7][1]=np.eye(5)[0]
    inputs=m.visible(x)
    v=x['companions'][1][0,1:]
    np.testing.assert_allclose(inputs['observed'][0,5:],v/v.sum())
    assert np.all(inputs['reliability'][1,5:]==0.)
    assert np.all(inputs['observed'][1,5:]==0.)
    t=x['companions'][7][2]
    h=.75*t+.25*x['companions'][1][2]
    np.testing.assert_allclose(inputs['observed'][2,5:],h[1:]/h[1:].sum())
    assert np.array_equal(inputs['key'],d)


def test_channels_and_missing_product_invariance():
    d,x,a,y=synthetic()
    inputs=m.visible(x)
    moments=m.complete(a,inputs,False)
    F,R=m.direct(moments,inputs,'full')
    assert F.shape==(len(d),6,9) and R.shape==(len(d),9)
    np.testing.assert_allclose(F.sum(1),0.,atol=1.e-13)
    # A perfect fit to the measured shapes leaves no proposed correction.
    exact=dict(inputs,observed=moments[0])
    np.testing.assert_allclose(m.direct(moments,exact,'full')[0],0.,atol=1.e-15)
    absent=dict(inputs,reliability=np.zeros_like(inputs['reliability']))
    np.testing.assert_allclose(m.direct(moments,absent,'full')[0],0.,atol=1.e-15)
    first,only=m.direct(moments,inputs,'first')
    np.testing.assert_allclose(first[:,:,5:],0.,atol=1.e-15)
    np.testing.assert_allclose(only[:,5:],0.,atol=1.e-15)
    assert abs(m.direct(moments,inputs,'separate')[0]-F).max()>1.e-6
    assert abs(m.direct(moments,inputs,'unpaired')[0]-F).max()>1.e-6


def test_mask_fits_projection_and_ablations():
    d,x,a,y=synthetic()
    inputs=m.visible(x)
    h=d==1
    mass=np.full(len(d),.2)
    with pytest.raises(ValueError):
        m.fit(d,h,inputs,mass,a,y)
    y[h]=np.nan
    pred,record=m.fit(d,h,inputs,mass,a,y)
    assert pred.shape==(8,h.sum(),6) and pred.min()>=0
    np.testing.assert_allclose(pred.sum(2),1.,atol=1.e-12,rtol=0.)
    np.testing.assert_allclose((pred[1]-a[h])[0],(pred[1]-a[h])[1],atol=1.e-13)
    np.testing.assert_allclose(m.base.project(a[h]+record['blocks'].sum(1)),pred[-1],atol=1.e-12)
    assert np.max(record['gradient'])<1.e-8
    changed=h.copy()
    changed[np.flatnonzero(h)[0]]=False
    with pytest.raises(ValueError):
        m.fit(d,changed,inputs,mass,a,y)
    # With no downstream product every learned adjustment vanishes.
    missing=dict(inputs,reliability=np.zeros_like(inputs['reliability']))
    pred,_=m.fit(d,h,missing,mass,a,y)
    np.testing.assert_allclose(pred,np.broadcast_to(a[h],pred.shape),atol=1.e-12)


def test_same_registered_benchmark():
    from scripts import systems_citrate_bridge_score as score
    assert len(set(m.NAMES))==8 and m.NAMES[-1]=='bridge1032'
    assert len(score.REFERENCES)==31 and score.REFERENCES[-2:]==['simplex1029','simplex1029/raw']
    assert score.PREVIOUS=='c4b0c0d6144dce4e1574b50983832b1af93596d7c4885e1cd7f8dddc003483ab'
    n=len(score.REFERENCES)
    terms,loss,group=score.extend(np.array([0,1,1]),score.REFERENCES,m.NAMES,np.zeros((3,n+8,6)))
    assert terms[-1]=='bridge1032' and loss.shape==(2,8+3*(8*n+28))
    assert len(group['controls'])==70 and len(group['own'])==3*(n+7)
    assert all(terms[i].endswith(' | bridge1032)') for i in group['own'])


def test_unrestricted_design_and_receiver_order():
    d,x,A,y=synthetic()
    inputs=m.visible(x)
    h=d==1
    mass=np.full(len(d),.2)
    y[h]=np.nan
    pred,info=m.fit(d,h,inputs,mass,A,y)
    # A left-out person's order cannot change fitted coefficients or predictions.
    perm=np.arange(len(d))
    perm[h]=perm[h][::-1]
    measured=dict(inputs)
    full=np.r_[perm,len(d)+np.arange(len(x['known']))]
    for k in ('observed','reliability','path','uniform','succinate'):
        measured[k]=inputs[k][full]
    other,check=m.fit(d,h,measured,mass,A[perm],y)
    np.testing.assert_allclose(other[:,::-1],pred,atol=1.e-11)
    np.testing.assert_allclose(check['coef'],info['coef'],atol=1.e-11)
    F,R=m.direct(m.complete(A,inputs,False),inputs,'full')
    H=m.design(F,R,'regression')
    b=np.arange(54.)/10.
    raw=R@b.reshape(9,6)
    np.testing.assert_allclose(H@b,raw-raw.mean(1,keepdims=True),atol=1.e-12)


def test_second_proxy_identifiable_after_conditioning():
    d,x,A,y=synthetic()
    inputs=m.visible(x)
    moments=m.complete(A,inputs,False)
    F,R=m.direct(moments,inputs,'full')
    altered=dict(inputs,observed=inputs['observed'].copy())
    altered['observed'][:len(d),5:]=altered['observed'][:len(d),5:][:,::-1]
    first=m.direct(moments,inputs,'first')[0]
    np.testing.assert_array_equal(first,m.direct(moments,altered,'first')[0])
    new,contrast=m.direct(moments,altered,'full')
    np.testing.assert_allclose(new[:,:,:5],F[:,:,:5])
    np.testing.assert_allclose(contrast[:,:5],R[:,:5])
    assert abs(F[:,:,5:]-new[:,:,5:]).max()>.001
