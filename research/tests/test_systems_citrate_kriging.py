"""999. Direct grouped refits, correlated errors, target exclusion and paired assessment."""
import numpy as np
import pytest

from scripts import systems_citrate_kriging as m
from scripts import systems_citrate_kriging_score as score


def test_block_deletion_matches_separate_fits_and_preserves_known_reference():
    rng = np.random.default_rng(16)
    d = np.array([3,5,3,5,8,2,2,3,5,8,2])
    role = np.arange(len(d))<7
    z = rng.normal(size=(len(d),4))*.1
    y = rng.normal(size=(len(d),3))
    K = m.kernels(z,d,role,True)
    assert K.shape==(8,len(d),len(d))
    assert np.min(np.linalg.eigvalsh(K))>.099999
    for j,kernel in enumerate(K):
        d2 = np.sum((z[0]-z[1])**2)
        h = .05 if j<4 else .5
        np.testing.assert_allclose(kernel[0,1],2.5+np.exp(-d2/h))
    training = np.flatnonzero(d!=2)
    query = np.flatnonzero((d==2)&role)
    known = np.flatnonzero(~role&(d==2))
    blocks = [np.flatnonzero((d[training]==person)&role[training]) for person in (3,5,8)]
    cv,actual = m.condition(K,training,blocks,query,known,y)
    assert actual.shape==(2,8,3) and cv.shape==(5,8,3)
    def direct(active,test):
        return np.stack([k[np.ix_(test,active)]@np.linalg.solve(k[np.ix_(active,active)],y[active])
                         for k in K],1)
    np.testing.assert_allclose(actual,direct(np.r_[training,known],query),atol=1.e-12)
    for group in blocks:
        use = np.delete(training,group)
        np.testing.assert_allclose(cv[group],direct(use,training[group]),atol=1.e-12)
    y[query] = np.nan
    y[known] += 1.
    revised,changed = m.condition(K,training,blocks,query,known,y)
    np.testing.assert_equal(revised,cv)
    assert np.max(abs(actual-changed))>.001
    np.testing.assert_allclose(changed,direct(np.r_[training,known],query),atol=1.e-12)


def test_weights_equal_constrained_quadratic_optimum():
    rng = np.random.default_rng(471)
    error = rng.normal(size=(7,8,5))
    u = rng.dirichlet(np.ones(7))
    w = m.shrink(error,u,'full')
    assert w.shape==(5,8)
    np.testing.assert_allclose(w.sum(1),1.,atol=1.e-13)
    terms = [sum(a*np.outer(v,v)/max(.002,np.sqrt(np.mean(v*v))) for a,v in zip(u,z))
             for z in error.transpose(2,0,1)]
    pooled = np.mean(terms,axis=0)
    for wi,S in zip(w,terms):
        A = .6*S+.4*pooled+.1*np.trace(pooled)/8*np.eye(8)
        np.testing.assert_allclose(A@wi,np.full(8,wi@A@wi),atol=1.e-12)
    control = m.shrink(error,u,'shared_risk')
    np.testing.assert_allclose(control,np.tile(control[0],(5,1)))
    np.testing.assert_allclose(m.shrink(error*0.,u,'full'),.125)
    np.testing.assert_allclose(m.shrink(error,u,'equal_gp'),.125)


def sample():
    rng = np.random.default_rng(999)
    d = np.array([0,2,1,0,1,3,2,4,4])
    def rows(n):
        spectra = [rng.dirichlet(np.ones(k),n) for k in (4,5,6,4,5,6)]
        return np.column_stack([*spectra[:2],rng.uniform(.4,.99,n),*spectra[2:]])
    q = rows(len(d))
    ref = rows(5)[d]
    y = rng.dirichlet(np.ones(6),len(d))*(1.-q[:,9,None])
    p = rng.dirichlet(np.ones(6),5)[d]*(1.-ref[:,9,None])
    return d,q,ref,p,y


def test_tumor_prediction_never_uses_its_own_or_other_held_target_data():
    d,q,ref,p,y = sample()
    full = lambda: np.column_stack([q,q-ref,p])
    held = d==0
    x = m.unpack(d,full(),[])
    for j in (None,0):
        inputs = m.target(d,x,y,j)
        with pytest.raises(ValueError):
            m.fold(inputs,held,inputs['observed'])
        truth = inputs['observed'].copy()
        truth[np.flatnonzero(held)] = np.nan
        out,w,empty = m.fold(inputs,held,truth)
        assert not empty and len(out)==len(m.MODES)
        np.testing.assert_allclose(out.sum(2),1.,atol=1.e-13)
        np.testing.assert_allclose(w.sum(2),1.,atol=1.e-12)
        assert out.min()>=0 and not w[1,:,[2,3,6,7]].any()
        if j==0:
            q[held,:4] = [1.,0.,0.,0.]
        else:
            y[held] = y[held,::-1]
        new = m.target(d,m.unpack(d,full(),[]),y,j)
        changed = new['observed'].copy()
        changed[np.flatnonzero(held)] = np.nan
        alternate,weights,_ = m.fold(new,held,changed)
        np.testing.assert_allclose(out,alternate,atol=1.e-12)
        np.testing.assert_allclose(w,weights,atol=1.e-12)


def test_empty_target_fallback_and_reference_rows_once():
    d,q,ref,p,y = sample()
    held = d==0
    q[~held,:4] = [1.,0.,0.,0.]
    x = m.unpack(d,np.column_stack([q,q-ref,p]),[])
    t = m.target(d,x,y,0)
    assert len(t['observed'])==len(d)+len(np.unique(d))
    observed = t['observed'].copy()
    observed[np.flatnonzero(held)] = np.nan
    pred,w,empty = m.fold(t,held,observed)
    assert empty and not w.any()
    np.testing.assert_allclose(pred,1./3.)


def test_roster_and_auxiliary_names_unique():
    assert len(score.AUX_RIVALS)==len(set(score.AUX_RIVALS))==45
    assert score.REFERENCES==score.prior_test.REFERENCES+['convolution993','convolution993/aligned']
    assert len(m.NAMES)==8 and m.NAMES[-1]=='kriging999'


def test_issuance_reports_weight_and_writes_all_sites(tmp_path,monkeypatch):
    files = {path:m.digest(m.REPO/path) for path in m.CODE}
    files[m.PROTO] = m.PLAN
    lock = ''.join(f'{pin}  {name}\n' for name,pin in files.items())
    (tmp_path/'program.sha256').write_text(lock)
    monkeypatch.setattr(m.sets,'record',lambda *_:dict(sites={k:{} for k in m.SITES}))
    monkeypatch.setattr(m,'panel',lambda *_:dict(max_weight=.25))
    m.issue(tmp_path)
    receipt = m.json.loads((tmp_path/'issued.json').read_text())
    assert receipt['study']==999 and list(receipt['sites'])==list(m.SITES)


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
    monkeypatch.setattr(score,'old_aux',lambda *args:rng.random((n,3,38)))
    records,drops,points,bounds,masked,meta = score.assess(tmp_path,'mock',dict(file=score.digest(file)),{})
    assert {rec['endpoint'] for rec in records}=={'TV'}
    assert len(records)==30*6 and len(drops)==30*3 and len(points)==meta['added']
    assert all(r['endpoint']=='bound' for r in bounds['intervals'])
    assert len(bounds['omissions'])==3
    assert len(masked['intervals'])==282 and len(masked['omissions'])==141
    with np.load(tmp_path/'scores/mock_new.npz',allow_pickle=False) as f:
        assert f['names'].tolist()==score.REFERENCES+m.NAMES
        assert f['err'].shape==(n,len(f['names']),6)
