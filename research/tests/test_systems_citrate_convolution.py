"""993. Explicit count transport, agreement, nested exclusions and roster checks."""
import numpy as np
import pytest

from scripts import systems_citrate_convolution as m
from scripts import systems_citrate_convolution_score as score


def test_source_error_padding_agreement_and_reference_replacement():
    a = np.array([[.2,.3,.5],[.4,.1,.5]])
    b = np.array([[.4,.3,.3],[.4,.4,.2]])
    p = np.array([[.2,.1,.7],[.3,.3,.4]])
    short = (a,b,p,np.array([1.,0.]))
    large = (np.c_[b,[0,0]],np.c_[a,[0,0]],np.c_[a,[0,0]],np.array([.1,0.]))
    x = m.signal([short,large],4,'ungated')
    # Both effective precisions are .1 for the first row. Neither source
    # supplies a value for the second row, so no division by zero is needed.
    expected = np.zeros((2,2,5))
    expected[0,0,:3] = .5*(b[0]-a[0])/1.003
    expected[0,1,:3] = .5*(a[0]-b[0])/1.004
    np.testing.assert_allclose(x,expected,atol=1.e-14)
    gate = .25+.75*abs(expected.sum(1))/(.01+abs(expected).sum(1))
    np.testing.assert_allclose(m.signal([short,large],4,'full'),expected*gate[:,None],atol=1.e-14)
    ref = m.signal([short],4,'reference')
    assert ref[0,0,1]>0 and ref[0,0,2]<0
    reverse = m.signal([short],4,'reversed')
    np.testing.assert_allclose(reverse[:,:,:3],m.signal([short],4,'full')[:,:,2::-1])
    assert not reverse[:,:,3:].any()


def test_endpoint_clipping_total_conservation_and_shared_offset():
    rng = np.random.default_rng(42)
    signed = rng.normal(size=(8,4,5))
    for c in (3,4,6):
        p = rng.dirichlet(np.ones(c),8)
        for offset in (-2,-1,0,1,2):
            expected = np.zeros((8,c,4))
            for i in range(len(p)):
                for j in range(4):
                    for k in range(5):
                        expected[i,max(0,min(c-1,k+offset)),j] += signed[i,j,k]
                    expected[i,:,j] -= signed[i,j].sum()*p[i]
            actual = m.shift(signed,p,offset)
            np.testing.assert_allclose(actual,expected,atol=1.e-14)
            np.testing.assert_allclose(actual.sum(1),0.,atol=1.e-14)


def test_train_scales_and_rotation_do_not_use_query_sources():
    rng = np.random.default_rng(19)
    start,ref = rng.dirichlet(np.ones(4),(2,6))
    train = np.arange(6)<4
    u = np.full(4,.25)
    x = rng.normal(size=(6,3,5))
    full = m.design(start,ref,x,train,u,'full')
    assert full.shape==(6,4,4+1+4+5*(1+3))
    np.testing.assert_allclose(full.sum(1),0.,atol=1.e-13)
    for mode,c in [('aligned',13),('common',14),('uncalibrated',24)]:
        term = m.design(start,ref,x,train,u,mode)
        assert term.shape==(6,4,c)
    rolled = m.design(start,ref,x,train,u,'cycled')
    np.testing.assert_equal(rolled[~train],full[~train])
    np.testing.assert_equal(rolled[:,:,:5],full[:,:,:5])
    np.testing.assert_equal(rolled[train,:,5:],np.roll(full[train,:,5:],1,axis=0))
    x[-1] *= 100
    np.testing.assert_equal(m.design(start,ref,x,train,u,'full')[:-1],full[:-1])


def test_agreement_does_not_remove_directional_information():
    # A perfectly concordant error predicts opposite corrections for two queries.
    p = np.tile([.5,.5],(10,1))
    signs = np.tile([1.,-1.],5)[:,None]
    shares = p+signs*np.array([.25,-.25])
    d = np.arange(10)
    held = d>=8
    obs = shares.copy()
    obs[held] = np.nan
    pred,empty = m.calibrate(d,held,[(p,shares,p,np.ones(10))],p,p,
                             ~held,np.ones(10),obs)
    assert not empty and pred[-1,0,0]>.55 and pred[-1,1,0]<.45
    np.testing.assert_allclose(pred.sum(2),1.,atol=1.e-13)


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
    assert len(set(m.NAMES))==8 and m.NAMES[-1]=='convolution993'
    assert score.REFERENCES==score.prior_test.REFERENCES+['percentile985','percentile985/count_axis']
    labels,loss,group = score.extend(d,['old'],m.NAMES,rng.normal(size=(len(d),9,6)))
    assert len(labels)==loss.shape[1]==8+3*36 and len(group['controls'])==70
    assert all(m.NAMES[-1] not in labels[i].replace('convolution993/','') for i in group['eligible'])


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
    monkeypatch.setattr(score,'old_aux',lambda *args:rng.random((n,3,30)))
    records,drops,points,bounds,masked,meta = score.assess(tmp_path,'mock',dict(file=score.digest(file)),{})
    assert {rec['endpoint'] for rec in records}=={'TV'}
    assert len(records)==28*6 and len(drops)==28*3 and len(points)==meta['added']
    assert all(r['endpoint']=='bound' for r in bounds['intervals'])
    assert len(bounds['omissions'])==3
    assert len(masked['intervals'])==234 and len(masked['omissions'])==117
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
