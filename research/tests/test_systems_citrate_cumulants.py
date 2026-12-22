"""Paired moment transport, masked validity, donor exclusion, scoring and rosters."""
import numpy as np
import pytest
from scipy.stats import binom

from scripts import systems_citrate_cumulants as m
from scripts import systems_citrate_cumulants_score as score


def test_binomial_change_transfers_exactly_between_carbon_counts():
    # log E[(1+t)^i] / n = log(1+p*t) for Binomial(n,p).
    def sample(n,p):
        return np.r_[.4,.6*binom.pmf(np.arange(n+1),n,p)]
    x,h = sample(3,.25),sample(3,.5)
    ctx = m.companions(x[None,None,:],h[None,None,:],[5])
    ref = sample(5,.5)[None,1:]/.6
    D,S,dm = m.propose(ctx,ref,'full')
    np.testing.assert_allclose(D,[[-.25,.25**2-.5**2]],atol=1.e-14)
    np.testing.assert_allclose(S,0.)
    np.testing.assert_allclose(dm,0.,atol=1.e-14)
    D2,S2,_ = m.propose(ctx,ref,'full',0)
    np.testing.assert_array_equal(D2,0.)
    np.testing.assert_array_equal(S2,0.)


def test_masking_removes_entire_compound_and_pooling_is_explicit():
    rng = np.random.default_rng(967)
    x,h = np.zeros((2,4,4,6))
    for j,c in enumerate([4,4,5,6]):
        x[:,j,:c],h[:,j,:c] = rng.dirichlet(np.ones(c),(2,4))
    p = m.sets.model.shares(h[:,2,:5])
    def proposal(mode):
        return m.propose(m.companions(x,h,[4,4,5,6]),p,mode,2)
    a = proposal('full')
    x[:,2] = 0.
    x[:,2,0] = 1.
    x[:,:2,:4] = rng.dirichlet(np.ones(4),(4,2))
    b = proposal('full')
    for s,t in zip(a,b,strict=True):
        np.testing.assert_array_equal(s,t)
    assert not np.allclose(a[0],proposal('pooled')[0])


def test_conditional_directions_shrink_and_respect_the_simplex():
    p = np.array([[.4,.3,.2,.1]])
    d = np.array([[.04,0.]])
    S = np.zeros((1,2,2))
    q,terms = m.adjust(p,p,d,S,'full')
    np.testing.assert_allclose(terms.sum(1),0.,atol=1.e-14)
    np.testing.assert_allclose(q,p+terms.sum(2))
    S[:,0,0] = 1.
    reliable,_ = m.adjust(p,p,d,S,'full')
    assert abs(reliable-p).sum()<abs(q-p).sum()
    extreme,first = m.adjust(p,p,d*100,S,'first')
    assert extreme.min()>=0 and first.shape==(1,4,1)
    np.testing.assert_allclose(extreme.sum(1),1.)
    no_change,_ = m.adjust(p,p,0*d,S,'full')
    np.testing.assert_allclose(no_change,p)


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
    pred,anchor,gap = m.fit(*args)
    aux = context["aux"][held]
    assert aux.shape==(2,9,5) and aux.min()>=0 and aux.max()<=1
    assert pred.shape==(8,2,6) and pred.min()>=0 and gap<1.e-8
    np.testing.assert_allclose(pred.sum(2),np.tile(mass[held],(8,1)),atol=1.e-13)
    np.testing.assert_allclose(anchor.sum(1),mass[held],atol=1.e-13)
    assembled = np.where(held[:,None,None],outer,nested)
    outer[~held] = np.nan
    # Require identical inputs. The linear solve can differ by one rounding unit.
    np.testing.assert_array_equal(np.where(held[:,None,None],outer,nested),assembled)
    np.testing.assert_allclose(pred,m.fit(*args)[0],atol=1.e-14,rtol=0.)
    assert len(set(m.NAMES))==8 and m.NAMES[-1]=='cumulants967'
    assert score.REFERENCES==score.prior_test.REFERENCES+['generator955']
    labels,loss,group = score.extend(d,['old'],m.NAMES,rng.normal(size=(len(d),9,6)))
    assert len(labels)==loss.shape[1]==8+3*36 and len(group['controls'])==70
    assert all(m.NAMES[-1] not in labels[i].replace('cumulants967/','') for i in group['eligible'])


def test_scored_bank_retains_names_and_separates_optimistic_limit(tmp_path,monkeypatch):
    rng = np.random.default_rng(692)
    n = 6
    d = np.repeat(np.arange(3),2)
    rows = np.arange(n)
    truth = rng.dirichlet(np.ones(6),n)
    errors = rng.dirichlet(np.ones(6),(n,len(score.REFERENCES)))-truth[:,None]
    pred = rng.dirichlet(np.ones(6),(len(m.NAMES),n))
    file = tmp_path/'mock_pred.npz'
    np.savez(file,names=m.NAMES,pred=pred,roster='toy',rows=rows,aux=rng.random((n,3,5)),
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
    monkeypatch.setattr(score,'old_aux',lambda *args:rng.random((n,3,4)))
    records,drops,points,bounds,masked,meta = score.assess(tmp_path,'mock',dict(file=score.digest(file)),{})
    assert {rec['endpoint'] for rec in records}=={'TV'}
    assert len(records)==23*6 and len(drops)==23*3 and len(points)==meta['added']
    assert all(r['endpoint']=='bound' for r in bounds['intervals'])
    assert len(bounds['omissions'])==3
    assert len(masked['intervals'])==54 and len(masked['omissions'])==27
    with np.load(tmp_path/'scores/mock_new.npz',allow_pickle=False) as f:
        assert f['names'].tolist()==score.REFERENCES+m.NAMES
        assert f['err'].shape==(n,len(f['names']),6)
