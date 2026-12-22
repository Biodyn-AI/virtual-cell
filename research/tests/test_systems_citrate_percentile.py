"""985. Calibration identities, double masking and donor exclusion."""
import numpy as np
import pytest

from scripts import systems_citrate_percentile as m
from scripts import systems_citrate_percentile_score as score


def test_recalibration_as_literal_piecewise_linear_cdf():
    rng = np.random.default_rng(16)
    for k,c in [(3,6),(5,3),(4,4)]:
        start = rng.dirichlet(np.ones(c),8)
        start[1] = np.eye(c)[1]
        a,b = rng.dirichlet(np.ones(k),(2,8))
        a[0] = np.eye(k)[0]
        expected = []
        correction = []
        for prior,forecast,actual in zip(start,a,b,strict=True):
            z = (forecast+.001)/(1+k*.001)
            y = (actual+.001)/(1+k*.001)
            F = np.interp(np.r_[0.,prior.cumsum()],np.r_[0.,z.cumsum()],np.r_[0.,y.cumsum()])
            expected.append(np.diff(F))
            shift = np.zeros(c)
            for i,err in enumerate(y-z):
                shift[min(c-1,i)] += err
            correction.append(shift)
        q = m.proposal(start,a,b,False)
        np.testing.assert_allclose(q,expected,rtol=0.,atol=1.e-12)
        np.testing.assert_allclose(m.proposal(start,a,a,False),start,atol=1.e-12)
        np.testing.assert_allclose(m.proposal(start,a,b,True),m.prior.project(start+correction),atol=1.e-12)
        np.testing.assert_equal(q[1],start[1])
        assert q.min()>=0 and np.abs(q.sum(1)-1.).max()<1.e-12


def test_only_two_sources_fall_back_to_the_remaining_reference_without_hidden_leak():
    rng = np.random.default_rng(24)
    x,h = rng.dirichlet(np.ones(4),(2,5,3))
    x[:,2] = [1.,0.,0.,0.]
    ctx = m.companions(x,h,[4,4,4],0)
    assert len(ctx)==2
    a,b,p,w = ctx[0]
    np.testing.assert_allclose(a,p)
    np.testing.assert_allclose(b,x[:,1,1:]/(1.-x[:,1,:1]))
    assert (w>0).all() and (ctx[1][-1]==0).all()
    x[:,0] = rng.dirichlet(np.ones(4),5)
    for left,right in zip(ctx,m.companions(x,h,[4,4,4],0),strict=True):
        for old,new in zip(left,right,strict=True):
            np.testing.assert_allclose(old,new)


def test_pooling_weights_and_earlier_calibration_only_control():
    rng = np.random.default_rng(3)
    start,p,truth = rng.dirichlet(np.ones(4),(3,11))
    train = np.arange(11)<8
    u = np.full(8,.125)
    w = rng.dirichlet(np.ones(8))
    a,b = rng.dirichlet(np.ones(3),(2,11))
    sources = [(a,b,a,np.full(11,.5)),(p,p,p,np.full(11,.2))]
    pool = m.proposals(start,sources)
    q = m.proposal(start,a,b,False)
    np.testing.assert_allclose(pool['full'],(.05*q+.2*start)/.25)
    np.testing.assert_allclose(pool['equal_sources'],(q+start)/2)
    single = m.adjust(start,p,truth[train],u,w,train,~train,q,'calibration')
    expected = m.prior.correct(start,p,truth[train],u,w,train,~train,np.empty((11,0)),'intercept')
    np.testing.assert_allclose(single,expected,atol=1.e-14)
    changed = q.copy()
    changed[-1] = p[-1]
    full = m.adjust(start,p,truth[train],u,w,train,~train,q,'full')
    alternate = m.adjust(start,p,truth[train],u,w,train,~train,changed,'full')
    np.testing.assert_allclose(full[:-1],alternate[:-1],atol=1.e-14)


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
    pred,anchor,gap,aux,empty = m.fit(*args)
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
    assert len(set(m.NAMES))==8 and m.NAMES[-1]=='percentile985'
    assert score.REFERENCES==score.prior_test.REFERENCES+['latent975']
    labels,loss,group = score.extend(d,['old'],m.NAMES,rng.normal(size=(len(d),9,6)))
    assert len(labels)==loss.shape[1]==8+3*36 and len(group['controls'])==70
    assert all(m.NAMES[-1] not in labels[i].replace('percentile985/','') for i in group['eligible'])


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
    monkeypatch.setattr(score,'old_aux',lambda *args:rng.random((n,3,22)))
    records,drops,points,bounds,masked,meta = score.assess(tmp_path,'mock',dict(file=score.digest(file)),{})
    assert {rec['endpoint'] for rec in records}=={'TV'}
    assert len(records)==26*6 and len(drops)==26*3 and len(points)==meta['added']
    assert all(r['endpoint']=='bound' for r in bounds['intervals'])
    assert len(bounds['omissions'])==3
    assert len(masked['intervals'])==186 and len(masked['omissions'])==93
    with np.load(tmp_path/'scores/mock_new.npz',allow_pickle=False) as f:
        assert f['names'].tolist()==score.REFERENCES+m.NAMES
        assert f['err'].shape==(n,len(f['names']),6)


def test_no_eligible_target_retains_the_original_shape():
    d = np.repeat(np.arange(4),2)
    held = d==0
    p = np.tile([.1,.4,.5],(len(d),1))
    forecasts,absent = m.calibrate(d,held,[],p,p,held,np.full(len(d),np.nan),
                                         np.full_like(p,np.nan))
    np.testing.assert_array_equal(forecasts,np.tile(p[held],(8,1,1)))
    assert absent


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
