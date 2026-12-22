"""Numerical and split checks for the historical citrate context fit."""
import numpy as np
import pytest
from scripts import systems_citrate_context as m
from scripts import systems_citrate_context_score as score


def test_isotope_contrasts_and_feature_groups():
    h = m.H
    np.testing.assert_allclose(h.T@h,np.eye(5),atol=1.e-14)
    np.testing.assert_allclose(h[:,0],np.array([1,-1,0,0,0,0])/np.sqrt(2))
    np.testing.assert_allclose(h.sum(0),0.,atol=1.e-14)
    widths = [4,5,6]
    z = np.arange(2*46+6+42)[None]
    groups = m.blocks(z,widths,True)
    np.testing.assert_equal(groups[0][0],np.r_[0:4,16:20,31:35])
    np.testing.assert_equal(groups[1][0],np.r_[4:9,20:25,35:40])
    np.testing.assert_equal(groups[2][0],np.r_[10:16,25:31,40:46])
    np.testing.assert_equal(groups[3][0],np.r_[46:98])
    reduced = m.blocks(z,widths,False)
    np.testing.assert_equal(reduced[3][0],np.r_[46:77,92:98])
    np.testing.assert_equal(reduced[4][0],np.r_[98:140])


def test_evidence_matches_one_signal():
    # Five identical blocks imply the pooled and full predictors coincide.
    t = np.array([[1.],[-1.]])
    features = np.array([[1.],[-1.],[2.]])
    fit,null = m.predict([features]*5,t,2)
    likelihood = np.sqrt([3.,19.])
    signal = np.array([4/3,36/19])
    expected = likelihood@signal/(2+likelihood.sum())
    np.testing.assert_allclose(null,2/(2+likelihood.sum()),rtol=1.e-12)
    np.testing.assert_allclose(fit[:,0,0],[expected,signal.mean()/2,expected,
                                      likelihood@signal/likelihood.sum()],atol=1.e-13)
    zero,p = m.predict([features]*5,np.zeros_like(t),2)
    np.testing.assert_equal(zero,0.)
    np.testing.assert_equal(p,1.)


def test_weighted_centering_and_no_repeats():
    rng = np.random.default_rng(815)
    x = rng.normal(size=(10,5))
    y = rng.normal(size=(7,5))
    d = np.r_[0,0,0,1,1,1,1,2,2,2]
    mass = rng.uniform(.03,.24,len(d))
    estimates,null = m.layers([x]*5,y,d,mass)
    assert estimates.shape==(6,3,5) and null.shape==(2,5)
    np.testing.assert_allclose(mass[7:]@estimates[0],np.zeros(5),atol=1.e-13)
    np.testing.assert_allclose(estimates[1],np.tile(estimates[1,:1],(3,1)))
    np.testing.assert_allclose(estimates[0]+estimates[1],estimates[-1],atol=1.e-14)
    singleton,_ = m.layers([x]*5,y,np.r_[np.arange(7),7,7,7],mass)
    np.testing.assert_equal(singleton[0],0.)


def test_outer_masking_totals_and_competitions():
    rng = np.random.default_rng(934)
    d = np.arange(14)//2
    mass = rng.uniform(.03,.25,len(d))
    nested = mass[:,None,None]*rng.dirichlet(np.ones(6),(len(d),6))
    outer = nested.copy()
    y = mass[:,None]*rng.dirichlet(np.ones(6),len(d))
    x = rng.uniform(size=(len(d),2*(31+4)+6))
    held = d==0
    nested[held] = np.nan
    args = (held,d,nested,outer,y,x,[4])
    with pytest.raises(ValueError):
        m.fit(*args)
    y[held] = np.nan
    pred,anchor,_,null = m.fit(*args)
    assert pred.shape==(8,2,6) and pred.min()>=0 and null.shape==(2,5)
    np.testing.assert_allclose(pred.sum(2),np.tile(mass[held],(8,1)),atol=1.e-13)
    np.testing.assert_allclose(anchor.sum(1),mass[held],atol=1.e-13)
    outer[~held] = np.nan
    np.testing.assert_equal(pred,m.fit(*args)[0])
    labels,loss,group = score.extend(d,['old'],m.NAMES,rng.normal(size=(len(d),9,6)))
    assert len(labels)==loss.shape[1]==8+3*36 and len(group['controls'])==70
    assert len(score.REFERENCES)==6 and score.REFERENCES[-1]=='distribution923'
    assert all(m.NAMES[-1] not in labels[i].replace('context934/','') for i in group['eligible'])
    assert loss.shape==(7,len(labels)) and labels[-1]==m.NAMES[-1]


def test_training_row_order_and_held_centering():
    rng = np.random.default_rng(42)
    contexts = [rng.normal(size=(16,i)) for i in (3,4,5,7,9)]
    d = np.repeat(np.arange(4),4)
    t = rng.normal(size=(12,5))
    mass = rng.uniform(.03,.25,len(d))
    ix = np.r_[rng.permutation(12),np.arange(12,16)]
    original,p = m.layers(contexts,t,d,mass)
    permuted,q = m.layers([x[ix] for x in contexts],t[ix[:12]],d[ix],mass[ix])
    np.testing.assert_allclose(permuted,original,atol=1.e-12)
    np.testing.assert_allclose(q,p,atol=1.e-12)
    for x in contexts:
        x[12:] *= 100.
    # A different query changes the predictions, never the evidence on training donors.
    changed,q = m.layers(contexts,t,d,mass)
    assert np.max(abs(changed-original))>1.e-4
    np.testing.assert_allclose(q,p,atol=1.e-12)
