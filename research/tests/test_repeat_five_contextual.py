import numpy as np
import pytest

from scripts import repeat_five_contextual as model
from scripts.repeat_five_fusion import moments as base_moments, fit as base_fit, predict as base_predict
from scripts.repeat_five_pattern import BITS


def sample(seed=4,n=9):
    rng=np.random.default_rng(seed)
    p=rng.dirichlet(np.full(64,.035),(36,n))
    p[2]=p[2].mean(0)
    return p,rng.integers(0,64,n)


def test_seven_anchors_and_feature_groups():
    p,_=sample()
    original=p.copy()
    extra=model.corrections(p)
    assert extra.shape==(56,9,64)
    slots=[5,11,17,33,34,35]
    mean=sum(p[i] for i in slots)/6
    for i,anchor in enumerate([*(p[j] for j in slots),mean]):
        for cell in [2,8]:
            q,c,r=anchor[cell],mean[cell],p[2,cell]
            channels=[np.clip(q-t,0,None) for t in (.02,.08,.25)]
            channels+=[q*(c@c),q*(q@q),q*r,q*np.log(1+64*r)/4,
                       q*min(1.,4*np.linalg.norm(q-c)**2)]
            for j,x in enumerate(channels):
                np.testing.assert_allclose(extra[8*i+j,cell],x-x.mean(),atol=2.e-15,rtol=0.)
    np.testing.assert_array_equal(p,original)


def test_moments_reproduce_the_prior_and_zero_constant_input():
    p,y=sample()
    g=model.moments(p,y)
    assert g.shape==(2,6,93,93)
    ids=np.r_[:36,92]
    np.testing.assert_allclose(g[:,:,ids,:][:,:,:,ids],base_moments(p,y)[0],atol=1.e-14)
    np.testing.assert_allclose(g[1,:,2],0.,atol=1.e-15)
    with pytest.raises(ValueError):model.moments(p,y+64)
    with pytest.raises(ValueError):model.moments(p[:35],y)


def test_held_answers_cannot_affect_fit_and_removals_are_exact():
    grams={s:model.moments(*sample(j)) for j,s in enumerate('abcd')}
    coef=model.fit(grams,'b')
    grams['b'][:]=np.nan
    np.testing.assert_array_equal(coef,model.fit(grams,'b'))
    assert coef.shape==(7,2,6,92)
    for i,absent in enumerate(([0,1,2],[3,4],[5,6],[7])):
        assert not coef[i,:,:,36:].reshape(2,6,7,8)[...,absent].any()
    assert not coef[4,:,:,36:84].any()
    assert coef[4,:,:,84:].any()
    assert np.linalg.norm(coef[5,:,:,36:])<np.linalg.norm(coef[6,:,:,36:])
    np.testing.assert_array_equal(coef[:,:,2],coef[:,:,5])
    with pytest.raises(ValueError):model.fit(grams,'other')
    with pytest.raises(ValueError):model.fit({'b':grams['b']},'b')


def test_direct_system_and_nested_437_prediction():
    p,y=sample(90)
    g=model.moments(p,y)
    coef=model.fit({'a':g},None)
    for j in [5,6]:
        penalty=np.r_[np.full(36,.0001),np.full(56,.001 if j==5 else .0003)]
        gram=g[1,2:].sum(0)
        np.testing.assert_allclose((gram[:-1,:-1]+np.diag(penalty))@coef[j,1,3],gram[:-1,-1],atol=1.e-13)
    parent=base_fit({'a':base_moments(p,y)},None)
    coef[-1,:,:,36:]=0
    coef[-1,:,:,:36]=parent[-1]
    bank=model.predict(p,coef)
    np.testing.assert_allclose(bank[-2:],base_predict(p,parent)[-2:],atol=1.e-13)
    np.testing.assert_allclose(bank[-1]@BITS,bank[-2]@BITS,atol=1.e-13)
    np.testing.assert_allclose(bank.sum(2),1.,atol=1.e-13)
    assert bank.min()>=0 and bank.shape==(8,9,64)


def test_cell_order_and_invalid_probabilities():
    p,y=sample()
    w=model.fit({'a':model.moments(p,y)},None)
    np.testing.assert_allclose(model.predict(p,w)[:,::-1],model.predict(p[:,::-1],w),atol=1.e-13)
    with pytest.raises(ValueError):model.predict(p,w[:-1])
    p[0,2,1]=np.nan
    with pytest.raises(ValueError):model.predict(p,w)
