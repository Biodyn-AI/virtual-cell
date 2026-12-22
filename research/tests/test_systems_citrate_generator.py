"""Masked reference reconstruction, held-donor exclusion and separate diagnostics."""
import numpy as np
import pytest
from scipy.stats import binom

from scripts import systems_citrate_generator as m
from scripts import systems_citrate_generator_score as score


def test_probability_law_and_one_step_analytic_solution():
    for c,matrices in m.kernels().items():
        assert matrices.shape==(256,c+1,c+1)
        np.testing.assert_array_equal(matrices[0],np.eye(c+1))
        np.testing.assert_allclose(matrices.sum(-1),1.,atol=1.e-14)
        assert matrices.min()>=0
        for (a,b,u,v),p in zip(m.GRID,matrices,strict=True):
            if u==v==0 and a+b>0:
                rate = (1.-np.exp(-a-b))/(a+b)
                np.testing.assert_allclose(p[0],binom.pmf(np.arange(c+1),c,a*rate),atol=2.e-14)
                np.testing.assert_allclose(p[-1],binom.pmf(np.arange(c+1),c,1.-b*rate),atol=2.e-14)


def test_masked_errors_never_enter_fit():
    rng = np.random.default_rng(954)
    costs = rng.random((7,6,256))
    valid = np.ones((7,6),bool)
    valid[0,2] = False
    baseline = m.masked(costs,valid)
    costs[:,0] += 1.
    costs[0,2] += 1000.
    changed = m.masked(costs,valid)
    np.testing.assert_array_equal(baseline[:,0],changed[:,0])
    np.testing.assert_allclose(changed[:,-1]-baseline[:,-1],np.ones((7,256))/valid.sum(1)[:,None])
    valid[1,1:] = False
    with pytest.raises(ValueError):
        m.masked(costs,valid)


def test_held_exclusion_paired_signals_and_roster():
    rng = np.random.default_rng(950)
    n = 15
    d = np.arange(n)//2
    mass = rng.uniform(.1,.4,n)
    def packet():
        parts = [rng.dirichlet(np.ones(w),n) for w in (4,5,6,4,5,6,4,5,6)]
        return np.column_stack([*parts[:2],1.-mass,*parts[2:]])
    a,b = packet(),packet()
    known = rng.dirichlet(np.ones(6),n)*mass[:,None]
    full = np.column_stack([a,a-b,known])
    context = m.contexts(full,[4,5,6],a.shape[1])
    assert context["valid"].all()
    nested = mass[:,None,None]*rng.dirichlet(np.ones(6),(len(d),6))
    outer = nested.copy()
    y = mass[:,None]*rng.dirichlet(np.ones(6),len(d))
    held = d==2
    nested[held] = np.nan
    args = (held,d,nested,outer,y,context)
    with pytest.raises(ValueError):
        m.fit(*args)
    y[held] = np.nan
    pred,anchor,gap,aux = m.fit(*args)
    assert aux.shape==(2,9,4) and aux.min()>=0 and aux.max()<=1
    assert pred.shape==(8,2,6) and pred.min()>=0 and gap<1.e-8
    np.testing.assert_allclose(pred.sum(2),np.tile(mass[held],(8,1)),atol=1.e-13)
    np.testing.assert_allclose(anchor.sum(1),mass[held],atol=1.e-13)
    assembled = np.where(held[:,None,None],outer,nested)
    outer[~held] = np.nan
    # Require identical inputs. The linear solve can differ by one rounding unit.
    np.testing.assert_array_equal(np.where(held[:,None,None],outer,nested),assembled)
    np.testing.assert_allclose(pred,m.fit(*args)[0],atol=1.e-14,rtol=0.)
    assert len(set(m.NAMES))==8 and m.NAMES[-1]=='generator955'
    assert score.REFERENCES==score.prior_test.REFERENCES+['channels950']
    labels,loss,group = score.extend(d,['old'],m.NAMES,rng.normal(size=(len(d),9,6)))
    assert len(labels)==loss.shape[1]==8+3*36 and len(group['controls'])==70
    assert all(m.NAMES[-1] not in labels[i].replace('generator955/','') for i in group['eligible'])


def test_scored_bank_retains_names_and_separates_optimistic_limit(tmp_path,monkeypatch):
    rng = np.random.default_rng(692)
    n = 6
    d = np.repeat(np.arange(3),2)
    rows = np.arange(n)
    truth = rng.dirichlet(np.ones(6),n)
    errors = rng.dirichlet(np.ones(6),(n,len(score.REFERENCES)))-truth[:,None]
    pred = rng.dirichlet(np.ones(6),(len(m.NAMES),n))
    file = tmp_path/'mock_pred.npz'
    np.savez(file,names=m.NAMES,pred=pred,roster='toy',rows=rows,aux=rng.random((n,3,4)),
             valid=np.ones((n,3),bool),compounds=['a','b','c'])
    (tmp_path/'scores').mkdir()
    # Pure aggregation test with a short synthetic schedule.
    weights = np.vstack([np.ones(3)/3,(1-np.eye(3))/2,np.eye(3)])
    previous = weights@score.old.average(d,abs(errors).sum(2)*.5)
    def history(*_):
        return (d,truth,np.ones(n),rows,'toy',errors,score.REFERENCES,previous.min(1),
                score.REFERENCES[previous[0].argmin()],len(score.REFERENCES),weights,[])
    monkeypatch.setattr(score,'history',history)
    monkeypatch.setattr(score.old,'verified_minimum',lambda x,w:(w@x).min(1))
    records,drops,points,bounds,masked,meta = score.assess(tmp_path,'mock',dict(file=score.digest(file)),{})
    assert {rec['endpoint'] for rec in records}=={'TV'}
    assert len(records)==22*6 and len(drops)==22*3 and len(points)==meta['added']
    assert all(r['endpoint']=='bound' for r in bounds['intervals'])
    assert len(bounds['omissions'])==3
    assert len(masked['intervals'])==24 and len(masked['omissions'])==12
    with np.load(tmp_path/'scores/mock_new.npz',allow_pickle=False) as f:
        assert f['names'].tolist()==score.REFERENCES+m.NAMES
        assert f['err'].shape==(n,len(f['names']),6)
