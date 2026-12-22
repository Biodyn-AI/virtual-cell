"""Direct tail changes and exclusion of hidden pilot profiles."""
import numpy as np
import pytest
from scripts import systems_citrate_tails as m
from scripts import systems_citrate_tails_score as score


def test_identity_and_coherent_support():
    rng = np.random.default_rng(763)
    p = rng.dirichlet(np.ones(6),9)
    q = m.change(p,np.zeros((9,4,5)),False)
    np.testing.assert_allclose(q,np.repeat(p[:,None],4,axis=1),atol=1.e-14)
    z = np.broadcast_to(np.eye(6)[2],p.shape)
    np.testing.assert_allclose(m.change(z,rng.normal(size=q[:,:,:5].shape),False),np.repeat(z[:,None],4,axis=1))
    changed = m.change(p,rng.normal(size=(9,4,5)),True)
    np.testing.assert_allclose(changed.sum(-1),1.,atol=1.e-14)
    assert changed.min()>=0


def test_hidden_target_is_neither_a_source_nor_a_pilot():
    rng = np.random.default_rng(816)
    sizes = [4,5,6,6]
    x,h = np.zeros((2,5,4,6))
    for j,c in enumerate(sizes):
        x[:,j,:c],h[:,j,:c] = rng.dirichlet(np.ones(c),(2,5))
    p = m.sets.model.shares(h[:,1,:5])
    def forecast():
        ctx = m.source(x,h,sizes)
        return [m.predict(ctx,p,mode,1) for mode in (*m.MODES[:4],'full')]
    a = forecast()
    x[:,1] = 0.
    x[:,1,0] = 1.
    b = forecast()
    for before,after in zip(a,b,strict=True):
        np.testing.assert_allclose(before,after,atol=1.e-14)
    x[:,2:] = 0.
    with pytest.raises(ValueError):
        forecast()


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
    assert len(set(m.NAMES))==8 and m.NAMES[-1]=='tails969'
    assert score.REFERENCES==score.prior_test.REFERENCES+['cumulants967']
    labels,loss,group = score.extend(d,['old'],m.NAMES,rng.normal(size=(len(d),9,6)))
    assert len(labels)==loss.shape[1]==8+3*36 and len(group['controls'])==70
    assert all(m.NAMES[-1] not in labels[i].replace('tails969/','') for i in group['eligible'])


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
    monkeypatch.setattr(score,'old_aux',lambda *args:rng.random((n,3,9)))
    records,drops,points,bounds,masked,meta = score.assess(tmp_path,'mock',dict(file=score.digest(file)),{})
    assert {rec['endpoint'] for rec in records}=={'TV'}
    assert len(records)==24*6 and len(drops)==24*3 and len(points)==meta['added']
    assert all(r['endpoint']=='bound' for r in bounds['intervals'])
    assert len(bounds['omissions'])==3
    assert len(masked['intervals'])==84 and len(masked['omissions'])==42
    with np.load(tmp_path/'scores/mock_new.npz',allow_pickle=False) as f:
        assert f['names'].tolist()==score.REFERENCES+m.NAMES
        assert f['err'].shape==(n,len(f['names']),6)
