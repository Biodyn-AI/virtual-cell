import numpy as np
import pytest
from scipy.optimize import approx_fprime
from scripts import systems_cd4_neighborhood as candidate


def toy(seed=141):
    rng=np.random.default_rng(seed)
    x=rng.poisson(1.7,(3,14,6))
    x[:,:,2]=0
    q=[rng.poisson(1.7,(n,6)) for n in (33,27,42)]
    for v in q:
        v[:,2]=0
    y=rng.poisson(1.1,(3,14))
    return x,y,q


def test_restricted_likelihood_and_derivatives_against_dense_covariance():
    x,y,q=toy()
    maps=candidate.design(x,q)
    for mode in candidate.MODES:
        fit=candidate.prepare(maps,y,mode)
        rho=np.linspace(-.9,.7,len(fit.initial))
        direct=lambda r:candidate.dense(fit,r)
        expected,_=direct(rho)
        gradient=approx_fprime(rho,lambda r:direct(r)[0],1.e-6)
        value,score,beta,gamma=candidate.solve(fit,rho)
        np.testing.assert_allclose(value,expected,rtol=0.,atol=2.e-10)
        np.testing.assert_allclose(score,gradient,rtol=0.,atol=2.e-5)
        reference=direct(rho)[1]
        np.testing.assert_allclose(np.r_[beta,gamma.ravel()],reference,atol=2.e-10,rtol=0.)


def test_group_masks_and_invariant_order():
    x,y,q=toy()
    maps=candidate.design(x,q)
    modes={mode:candidate.prepare(maps,y,mode) for mode in candidate.MODES}
    assert [len(v.initial) for v in modes.values()]==[9,8,11,13,13]
    perm=[1,2,0]
    order=[np.arange(len(v))[::-1] for v in q]
    remapped=candidate.design(x[perm],[q[i][order[i]] for i in perm])
    first=modes['full']
    second=candidate.prepare(remapped,y[perm],'full')
    for item in (first,second):
        assert np.isfinite(item.X).all()
        np.testing.assert_allclose(item.X.mean(1),0.,atol=1.e-12)
        np.testing.assert_allclose(item.Z.mean(1),0.,atol=1.e-12)
    z=np.zeros(len(first.initial))
    left=candidate.predict(first,*candidate.solve(first,z)[2:])
    right=candidate.predict(second,*candidate.solve(second,z)[2:])
    blocks=np.split(left,np.cumsum(list(map(len,q)))[:-1])
    np.testing.assert_allclose(right,np.concatenate([blocks[i][order[i]] for i in perm]),atol=2.e-10)
    with pytest.raises(ValueError):
        candidate.prepare(maps,y,'other')


def test_same_reference_rank_under_monotone_changes_and_flat_assay():
    x,y,q=toy()
    a=candidate.design(x,q)
    b=candidate.prepare(a,y,'full')
    c=candidate.prepare(a,2+y*y,'full')
    np.testing.assert_array_equal(b.y,c.y)
    blank=candidate.prepare(a,np.zeros_like(y),'full')
    _,_,beta,gamma=candidate.solve(blank,np.zeros(len(blank.initial)))
    np.testing.assert_allclose(candidate.predict(blank,beta,gamma),.5,atol=1.e-12)


def test_reject_other_laboratory():
    with pytest.raises(ValueError):
        candidate.read_site('unregistered')


def test_evidence_fit_improves_or_holds_and_anchor_fixed():
    x,y,q=toy()
    maps=candidate.design(x,q)
    for mode in ('full','fixed'):
        fit=candidate.prepare(maps,y,mode)
        rho,beta,gamma,info=candidate.optimize(fit,mode)
        assert info['objective']<=info['initial']+1.e-10
        assert np.isfinite(rho).all() and max(abs(rho))<=5.
        if mode=='fixed':
            np.testing.assert_array_equal(rho,0.)
        raw=candidate.dense(fit,rho)[1]
        np.testing.assert_allclose(np.r_[beta,gamma.ravel()],raw,atol=2.e-10,rtol=0.)
        check=candidate.predict(fit,beta,gamma)
        assert len(check)==sum(map(len,q))
        for part in np.split(check,np.cumsum(list(map(len,q)))[:-1]):
            np.testing.assert_allclose(part.mean(),.5,atol=2.e-13)


def test_six_visible_markers_and_no_earlier_predictions(tmp_path,monkeypatch):
    x,y,q=toy()
    import json
    read=candidate.inputs
    bank=tmp_path/'bank'
    marker=tmp_path/'marker'
    (bank/'inputs').mkdir(parents=True)
    (marker/'inputs').mkdir(parents=True)
    monkeypatch.setattr(read,'BANK',bank)
    monkeypatch.setattr(read,'PREV',marker)
    people={}
    ends=np.arange(1,4)*10
    for i in range(3):
        file=bank/'inputs'/f'{i}.npz'
        a=np.resize(x[i],(128,6))
        np.savez(file,x=a[:,:5],y=np.column_stack([np.resize(y[i],128),a[:,5]]),
                 query=q[i][:10,:5],ids=np.arange(10)+10*i,reference_ids=np.arange(100,228))
        people[str(i)]=read.sha(file)
    site='CAVA'
    ids=np.arange(30)
    path=marker/'inputs'/'CAVA_CD8.npz'
    np.savez(path,ids=ids,ends=ends,extra=np.concatenate([v[:10,5] for v in q]),marker='CD8')
    manifest=marker/'inputs'/'issued.json'
    manifest.write_text(json.dumps({'files':{path.name:read.sha(path)}}))
    monkeypatch.setattr(read,'manifest',lambda:{site:people})
    monkeypatch.setattr(read,'INPUT',read.sha(manifest))
    a,b,c,d,e=candidate.read_site(site)
    assert a.shape==(3,128,6) and b.shape==(3,128)
    np.testing.assert_array_equal(c,[v[:10] for v in q])
    np.testing.assert_array_equal(d,ids)
    np.testing.assert_array_equal(e,ends)
    with path.open('ab') as out:
        out.write(b'0')
    with pytest.raises(ValueError):
        candidate.read_site(site)
