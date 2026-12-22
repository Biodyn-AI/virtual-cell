"""Synthetic tests for the registered 1060 hybrid."""
import numpy as np
import pytest
from scripts import citrate1060 as model
from test_citrate1056 import panels


def test_weights_cover_grid_and_worst_case_tv():
    W=model.GRID
    assert W.shape==(455,4) and len(np.unique(W,axis=0))==455
    np.testing.assert_array_equal(W,np.asarray(sorted(map(tuple,W))))
    np.testing.assert_allclose(W.sum(1),1.)
    a=np.random.default_rng(16).dirichlet(np.ones(6),4)
    q=W@a
    anchor=a.mean(0)
    cost=model.tv(q-anchor)
    for truth in [*a,anchor]:
        assert np.all(model.tv(q-truth)-model.tv(anchor-truth)<=cost+1.e-12)
    np.testing.assert_allclose(model.tv(q-anchor)-model.tv(anchor-anchor),cost)


def test_packet_groups_and_program_exclusion():
    p,y=panels()
    q=model.crossfit(p,{'Michigan':y['Michigan']},'Texas')
    assert set(q['d'][q['fold']==0])=={0}
    assert np.all(np.isfinite(q['vertices']))
    np.testing.assert_allclose(q['vertices'].sum(2),1.)
    # Changing a validation person's answer cannot alter its four estimates.
    y['Michigan'][:2]=y['Michigan'][:2,::-1]
    amended=model.crossfit(p,{'Michigan':y['Michigan']},'Texas')
    np.testing.assert_array_equal(q['vertices'][:2],amended['vertices'][:2])
    with pytest.raises(ValueError):
        model.crossfit(p,{'Michigan':y['Michigan'],'Kidney':y['Kidney']},'Texas')


def test_penalty_matches_person_level_definition():
    rng=np.random.default_rng(77)
    d=np.array([0,0,1,1,1,2])
    p=rng.dirichlet(np.ones(6),4)
    gain=rng.normal(size=(6,12))
    mean,uncertainty=model.risk(d,p,gain)
    for i,weights in enumerate(p):
        mu=np.average(gain,weights=weights,axis=0)
        terms=[np.sum((weights[:,None]*(gain-mu))[d==k],axis=0) for k in np.unique(d)]
        np.testing.assert_allclose(mean[i],mu)
        np.testing.assert_allclose(uncertainty[i],np.linalg.norm(terms,axis=0))


def test_absent_support_recovers_anchor_and_duplicate_invariance():
    rng=np.random.default_rng(2)
    x=rng.random((3,4))
    z=np.vstack([x,100*np.ones((1,4))])
    first=model.reliability(np.arange(3),x,z)
    repeat=model.reliability(np.repeat(np.arange(3),2),np.repeat(x,2,axis=0),z)
    np.testing.assert_allclose(first[0],repeat[0].reshape(len(z),3,2).sum(2),atol=1.e-10)
    np.testing.assert_allclose(first[1],repeat[1],atol=1.e-10)
    assert first[1][-1]==0. and np.all(first[1][:-1]>0.)
    vertices=rng.dirichlet(np.ones(6),(4,4))
    worst=model.tv(np.einsum('ij,tjk->tik',model.GRID,vertices)-vertices.mean(1)[:,None])
    chosen=model.choose(np.zeros(4),np.zeros_like(worst),np.zeros_like(worst),worst)
    np.testing.assert_allclose(model.GRID[chosen],.25)


def test_hybrid_conserves_fraction_and_scores_all_rivals():
    from scripts.citrate1060_score import assess
    p,y=panels()
    train={'Michigan':y['Michigan']}
    cv=model.crossfit(p,train,'Texas')
    base=model.old.transfer(p,train,'Texas')
    bank,stats=model.blend(cv,p['Texas'],base)
    assert list(bank)==list(model.NAMES)
    assert np.all((stats['support']>=0.)&(stats['support']<=1.))
    for forecast in bank.values():
        np.testing.assert_allclose(forecast.sum(1),p['Texas']['m'],atol=1.e-12)
        assert np.all(forecast>=0.)
    points,checks,drops=assess('Texas',p['Texas']['d'],y['Texas'],bank)
    fields={r['comparison']:r['competitors'] for r in checks}
    assert len(points)==1080 and len(checks)==192 and len(drops)==128
    assert fields['previous']==477 and fields['controls']==92
    assert fields['field']==1001 and fields['expanded']==1079
