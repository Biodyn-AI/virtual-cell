import numpy as np
import pytest

from scripts import repeat_five_slopes as model
from scripts.repeat_five_stack import moment


def explicit(x,penalty,alpha,beta):
    # Direct reference fit with a block for each active main effect and interaction.
    s,m,n,p=x.shape
    p-=1
    count=1+(m if alpha else 0)+(s*m if beta else 0)
    design=np.zeros((s,m,n,count,p))
    design[:,:,:,0]=x[:,:,:,:p]
    weights=[penalty]
    if alpha:
        weights.extend([penalty*alpha/m]*m)
    if beta:
        weights.extend([penalty*beta/(s*m)]*(s*m))
    for j in range(m):
        if alpha:design[:,j,:,j+1]=x[:,j,:,:p]
        if beta:
            for i in range(s):
                index=1+(m if alpha else 0)+m*i+j
                design[i,j,:,index]=x[i,j,:,:p]
    augmented=np.vstack([design.reshape(s*m*n,-1),np.diag(np.sqrt(np.concatenate(weights)*s*m*n))])
    coef=np.linalg.lstsq(augmented,np.r_[x[:,:,:,-1].ravel(),np.zeros(count*p)],rcond=None)[0]
    return coef.reshape(count,p)


@pytest.mark.parametrize('alpha,beta',[(16.,64.),(None,64.),(16.,None),(None,None)])
def test_nested_matches_full_rectangular_fit(alpha,beta):
    rng=np.random.default_rng(42)
    x=rng.normal(size=(4,3,11,8))
    x[:,:,:,3]=x[:,:,:,0]
    g=x.transpose(0,1,3,2)@x/11
    penalty=np.array([.01,.01,.001,.1,.001,.01,.1])
    target=explicit(x,penalty,alpha,beta)
    common,marker,site=model.nested(g,penalty,alpha,beta)
    np.testing.assert_allclose(common,target[0],rtol=0.,atol=2.e-12)
    np.testing.assert_allclose(marker,target[1:4] if alpha else np.zeros((3,7)),rtol=0.,atol=2.e-12)
    np.testing.assert_allclose(site,target[-12:].reshape(4,3,7) if beta else np.zeros((4,3,7)),rtol=0.,atol=2.e-12)


def test_rotating_proteins_and_training_studies():
    rng=np.random.default_rng(50)
    x=rng.normal(size=(3,5,20,6))
    g=x.transpose(0,1,3,2)@x/20
    penalty=np.full(5,.0001)
    b,a,d=model.nested(g,penalty,16.,64.)
    y,z,w=model.nested(g[::-1,::-1],penalty,16.,64.)
    np.testing.assert_allclose(y,b,atol=1.e-12)
    np.testing.assert_allclose(z,a[::-1],atol=1.e-12)
    np.testing.assert_allclose(w,d[::-1,::-1],atol=1.e-12)


def test_every_legacy_moment_and_no_target_reuse():
    rng=np.random.default_rng(115)
    grams={}
    for s in ('a','b','c'):
        x=rng.normal(size=(41,6,127))*.05
        y=rng.uniform(size=(41,6))
        grams[s]=model.moments(x,y)
        np.testing.assert_allclose(grams[s].mean(0),moment(x,y),atol=1.e-14)
    fits,reports=model.fit(grams,'b')
    grams['b'][:]=np.nan
    altered,_=model.fit(grams,'b')
    np.testing.assert_array_equal(fits,altered)
    assert fits.shape==(8,6,127) and len(reports)==8
    assert max(reports.values())<1.e-10
    assert not fits[5,:,126].any() and not fits[6,:,95:97].any()
    assert fits[-1,:,126].any() and fits[-1,:,95:97].any()
    assert not fits[:,:,93].any()
    np.testing.assert_array_equal(fits[0],np.broadcast_to(fits[0,0],(6,127)))
    assert np.unique(fits[-1],axis=0).shape[0]==6
    q=model.predict(x,fits)
    assert q.shape==(8,41,6) and q.min()>=0 and q.max()<=1
    np.testing.assert_allclose(q.mean(1),.5,atol=1.e-13)
    with pytest.raises(ValueError):model.fit(grams,'missing')
    with pytest.raises(ValueError):model.fit({'b':grams['b']},'b')
