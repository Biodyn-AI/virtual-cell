"""Cross-view agreement, fold-local fitting, hidden-target exclusion and scoring."""
import numpy as np
import pytest
from scripts import systems_citrate_latent as m
from scripts import systems_citrate_latent_score as score


def test_training_scales_and_coordinates_exclude_target_and_held_rows():
    rng = np.random.default_rng(311)
    n = 18
    train = np.arange(n)>3
    u = m.donor_weights(np.arange(n)[train]//3)
    x,h = rng.dirichlet(np.ones(6),(2,n,4))
    for mode in ('linear','pca','unpaired','full'):
        def basis():
            views = m.operators(x,h,train,u,mode)
            return m.coordinates(views,train,u,2)
        z,e = basis()
        assert z.shape==(n,3) and np.all(e>0)
        np.testing.assert_allclose(z[train].T@(u[:,None]*z[train]),np.diag(e),rtol=0.,atol=1.e-11)
        np.testing.assert_allclose(u@z[train],0.,atol=1.e-11)
        x[:,2] = rng.dirichlet(np.ones(6),n)
        z2,_ = basis()
        np.testing.assert_allclose(z@z.T,z2@z2.T,atol=1.e-11)
        x[:3] = rng.dirichlet(np.ones(6),(3,4))
        z3,e3 = basis()
        np.testing.assert_allclose(z[3:]@z[3:].T,z3[3:]@z3[3:].T,atol=1.e-11)
        np.testing.assert_allclose(e,e3,atol=1.e-11)


def test_tied_coordinates_are_not_arbitrarily_truncated():
    train = np.ones(6,bool)
    u = np.full(6,1./6)
    H = np.eye(6)-1./6
    features,e = m.coordinates((H/np.sqrt(1/6))[None],train,u,None)
    assert features.shape==(6,5)
    np.testing.assert_allclose(e,1.)
    z,e = m.coordinates(np.zeros((1,6,6)),train,u,None)
    assert z.shape==(6,0) and not len(e)


def test_repeated_ridge_solves_and_simplex():
    # The sole residual is constant. The same scalar equation is solved for each channel.
    n = 6
    train = np.arange(n)>1
    u = np.full(4,.25)
    p = np.full((n,2),.5)
    y = np.tile([.7,.3],(4,1))
    value = m.correct(p,p,y,u,u,train,~train,np.empty((n,0)),'full')
    b = 0.
    for _ in range(8):
        weight = 1./np.hypot(.1,1.-.25*b)
        b = .25*weight/(1.+.25**2*weight)
    np.testing.assert_allclose(value,np.tile([.5+.05*b,.5-.05*b],(2,1)),atol=1.e-14)
    np.testing.assert_allclose(m.project(np.array([[-.1,.6,.7]])),[[0.,.45,.55]],atol=1.e-14)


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
    pred,anchor,gap,aux,empty,_ = m.fit(*args)
    assert empty==0
    assert aux.shape==(2,9,8,5) and aux.min()>=0 and aux.max()<=1.+1.e-14
    assert pred.shape==(8,2,6) and pred.min()>=0 and gap<1.e-8
    np.testing.assert_allclose(pred.sum(2),np.tile(mass[held],(8,1)),atol=1.e-13)
    np.testing.assert_allclose(anchor.sum(1),mass[held],atol=1.e-13)
    assembled = np.where(held[:,None,None],outer,nested)
    outer[~held] = np.nan
    # Require identical inputs. The linear solve can differ by one rounding unit.
    np.testing.assert_array_equal(np.where(held[:,None,None],outer,nested),assembled)
    np.testing.assert_allclose(pred,m.fit(*args)[0],atol=1.e-14,rtol=0.)
    # Change every eligible held tumor value for one auxiliary (including its mass).
    # All eight estimates for that hidden profile must be unchanged in both held rows.
    a[held,:4] = rng.dirichlet(np.ones(4),held.sum())
    altered = m.contexts(np.column_stack([a,a-b,known]),[4,5,6],a.shape[1])
    revised = m.fit(*args[:-1],altered)[3]
    np.testing.assert_allclose(aux[:,0],revised[:,0],rtol=0.,atol=1.e-12)
    np.testing.assert_allclose(aux.sum(3),1.,atol=1.e-13)
    assert len(set(m.NAMES))==8 and m.NAMES[-1]=='latent975'
    assert score.REFERENCES==score.prior_test.REFERENCES+['tails969']
    labels,loss,group = score.extend(d,['old'],m.NAMES,rng.normal(size=(len(d),9,6)))
    assert len(labels)==loss.shape[1]==8+3*36 and len(group['controls'])==70
    assert all(m.NAMES[-1] not in labels[i].replace('latent975/','') for i in group['eligible'])


def test_scored_bank_retains_names_and_separates_optimistic_limit(tmp_path,monkeypatch):
    rng = np.random.default_rng(692)
    n = 6
    d = np.repeat(np.arange(3),2)
    rows = np.arange(n)
    truth = rng.dirichlet(np.ones(6),n)
    errors = rng.dirichlet(np.ones(6),(n,len(score.REFERENCES)))-truth[:,None]
    pred = rng.dirichlet(np.ones(6),(len(m.NAMES),n))
    file = tmp_path/'mock_pred.npz'
    np.savez(file,names=m.NAMES,pred=pred,roster='toy',rows=rows,aux=rng.random((n,3,8)),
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
    monkeypatch.setattr(score,'old_aux',lambda *args:rng.random((n,3,14)))
    records,drops,points,bounds,masked,meta = score.assess(tmp_path,'mock',dict(file=score.digest(file)),{})
    assert {rec['endpoint'] for rec in records}=={'TV'}
    assert len(records)==25*6 and len(drops)==25*3 and len(points)==meta['added']
    assert all(r['endpoint']=='bound' for r in bounds['intervals'])
    assert len(bounds['omissions'])==3
    assert len(masked['intervals'])==138 and len(masked['omissions'])==69
    with np.load(tmp_path/'scores/mock_new.npz',allow_pickle=False) as f:
        assert f['names'].tolist()==score.REFERENCES+m.NAMES
        assert f['err'].shape==(n,len(f['names']),6)


def test_no_eligible_target_retains_the_original_shape():
    d = np.repeat(np.arange(4),2)
    held = d==0
    p = np.tile([.1,.4,.5],(len(d),1))
    forecasts,absent,rank = m.calibrate(d,held,{},0,p,p,held,np.full(len(d),np.nan),
                                         np.full_like(p,np.nan))
    np.testing.assert_array_equal(forecasts,np.tile(p[held],(8,1,1)))
    assert absent and rank==0


def test_matched_reference_anchors_are_invariant_to_missing_target():
    rng = np.random.default_rng(132)
    n = 8
    widths = (4,5,6,4,5,6)
    x,h = [[rng.dirichlet(np.ones(c),n) for c in widths] for _ in range(2)]
    def build():
        a = np.column_stack([*x[:2],np.full(n,.8),*x[2:]])
        b = np.column_stack([*h[:2],np.full(n,.8),*h[2:]])
        return m.contexts(np.column_stack([a,a-b,np.full((n,6),.2/6)]),[],a.shape[1])
    before = build()
    x[1][:] = [1.,0.,0.,0.,0.]
    after = build()
    assert not after['valid'][:,1].any()
    np.testing.assert_allclose(before['starts'][1][1],after['starts'][1][1],atol=1.e-13)
