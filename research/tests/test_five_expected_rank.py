"""Small invented panels, including ties, empty bins and the upper tail."""
import numpy as np
import pytest
from scipy.stats import rankdata

from scripts import five_expected_rank as model
from scripts import repeat_five_support as support


def test_brute_force_midrank():
    rng=np.random.default_rng(16)
    p=rng.dirichlet(np.ones(65),size=(6,4,6))
    cdf=np.cumsum(p,axis=-1)[...,:64]
    y=rng.integers(0,20,size=(7,6))
    scores,aux=model.expected(cdf,y)
    assert scores.shape==(4,6,12) and aux.shape==(4,6,3)
    assert np.max(abs(scores.mean(0)))<1.e-14
    mid=np.tril(np.ones((65,65)))-.5*np.eye(65)
    for j in (0,5):
        for m in (1,4):
            q=p[j,:,m]
            refs=np.eye(65)[np.searchsorted(model.GRID,y[:,m])]
            naive=(q@mid@q.T).mean(1)
            np.testing.assert_allclose(scores[:,m,j],naive-.5,atol=2.e-15)
            ref=(q@mid@refs.T).mean(1)
            np.testing.assert_allclose(scores[:,m,6+j],.75*(ref-ref.mean()),atol=2.e-15)
    with pytest.raises(ValueError):
        model.expected(cdf[...,::-1],y)
    cdf[1,2,2,2]=np.nan
    with pytest.raises(ValueError):
        model.expected(cdf,y)


def test_ties_exact_and_coarsened():
    values=np.array([0,0,1,16,7000,8000])
    x=np.tile(values[:,None],(1,6))
    cdf=np.stack([x[...,None]<=model.GRID]*6).astype(float)
    expected,aux=model.expected(cdf,x)
    tied=rankdata(np.searchsorted(model.GRID,values))-.5
    np.testing.assert_allclose(expected[:,0,0],tied/len(values)-.5,atol=2.e-15)
    np.testing.assert_allclose(aux[:,:,1:],0.,atol=2.e-15)
    assert expected[-1,0,0]==expected[-2,0,0]
    assert np.allclose(model.expected(np.ones_like(cdf),x)[0],0.)


def test_local_penalties_match_explicit_equations():
    rng=np.random.default_rng(81)
    x=rng.normal(size=(3,128,6,12))
    y=rng.normal(size=x.shape[:-1])
    fit=model.local_weights(x,y)
    assert fit.shape==(3,6,12)
    eye=np.eye(12)
    for m in (0,5):
        pooled=x[:,:,m].reshape(-1,12)
        scale=.0001*len(pooled)
        lab=np.linalg.solve(pooled.T@pooled+scale*eye, pooled.T@y[:,:,m].ravel()+scale*eye[0])
        for i in range(3):
            block=x[i,:,m]
            scale=.002*128
            base=np.linalg.solve(block.T@block+scale*eye,block.T@y[i,:,m]+scale*lab)
            np.testing.assert_allclose(fit[i,m],base,rtol=0.,atol=2.e-13)


def test_crossfit_labels_and_bounds():
    rng=np.random.default_rng(5)
    y=rng.integers(0,32,size=(2,128,6))
    order=np.stack([rng.permutation(128) for i in range(2)]).reshape(2,4,32).transpose(1,0,2)
    q=np.sort(rng.random((2,6,32,6,64)),axis=-1)
    blocks=[(omit,q) for omit in order]
    fit=model.reference_fit(y,blocks)
    assert fit.shape==(2,6,12)
    with pytest.raises(ValueError):
        model.reference_fit(y,blocks[:3]+[blocks[0]])
    ref=np.zeros((32,6))
    result,features=model.transform(q[0],y[0],fit[0],ref)
    assert result.shape==(2,32,6) and features.shape==(32,6,25)
    for arr in result:
        assert arr.min()>=0 and arr.max()<=1
        np.testing.assert_allclose(arr.mean(0),.5,atol=2.e-14)
    np.testing.assert_allclose(features.mean(0),0.,atol=2.e-14)


def test_held_site_excluded_and_support_reconstructs():
    rng=np.random.default_rng(910)
    grams={}
    old={}
    for site in ('A','B','C'):
        prev=rng.normal(size=(42,6,199))*.07
        extra=rng.normal(size=(42,6,25))*.05
        x=model.extend(prev,extra)
        y=rng.random((42,6))
        grams[site]=model.moments(x,y)
        old[site]=support.moments(prev,y)
    weights,error=model.fit(grams,'B')
    assert error<1.e-10
    previous=support.fit(old,'B')[0][-1]
    np.testing.assert_allclose(weights[0,:,:199],previous,rtol=0.,atol=1.e-12)
    assert not weights[0,:,199:].any()
    assert not weights[4,:,199:224].any()
    assert not weights[-1,:,224:].any()
    grams['B'][:]=np.nan
    np.testing.assert_array_equal(weights,model.fit(grams,'B')[0])
    assert model.predict(x,weights).shape==(7,42,6)


def test_every_pair_direct_losses():
    rng=np.random.default_rng(3)
    labels=['alpha','beta','gamma','omega']
    p=rng.uniform(size=(4,31,6))
    y=rng.uniform(size=(31,6))
    names,members=model.field(labels)
    assert len(set(names))==len(members)==22
    scores=model.losses(p,y,members)
    for i,(a,b,w) in enumerate(members):
        naive=((w*p[int(a)]+(1-w)*p[int(b)]-y)**2).mean(0)
        np.testing.assert_allclose(scores[:,i],naive,rtol=0.,atol=3.e-16)
    assert names[10]=='25:alpha+beta'
    with pytest.raises(ValueError):
        model.field(['a','a'])


def test_groups_include_every_nominee_mixture_and_public_bank():
    from scripts import five_expected_rank_run as run
    old=list(run.CONVENTIONAL)+list(run.PUBLIC)+[f'control{i}' for i in range(333)]+['support']
    assert len(old)==354
    labels=old+list(model.METHODS)
    names,spec=model.field(labels)
    groups=run.groups(labels,names,spec)
    assert len(groups['full'])==len(names)-1
    assert len(groups['eligible'])==361+3*361*360//2
    assert len(groups['old'])==354+3*354*353//2
    assert len(groups['original506'])==186738
    assert len(groups['combined'])==20+3*20*19//2
    assert len(groups['public'])==92
    assert names.index('support+expected_full') in groups['full']
    assert names.index('support+expected_full') not in groups['eligible']


def test_qualification_requires_same_two_sites_and_all_omissions():
    from scripts import five_expected_rank_run as run
    def trial(clear):
        a,b=(.05,.2) if clear else (-.01,.2)
        return {'gain':.1,'interval97_5':[a,b],'leave_one_gain':[.1,.1]}
    records={s:{k:{'16384':trial(True),'65536':trial(True)}
                for k in ('full','support','expected_rotated')} for s in ('A','B')}
    assert run.verdict(records)['attribution']
    records['A']['support']['65536']['leave_one_gain'][0]=0
    assert run.verdict(records)['historical'] and not run.verdict(records)['attribution']
    records['B']['full']['16384']['interval97_5'][0]=-.01
    assert not run.verdict(records)['historical']


def test_integrity_on_archived_members(tmp_path):
    from scripts import five_expected_rank_run as run
    path=tmp_path/'member'
    path.write_text('first')
    pin=run.digest(path)
    assert run.checked(path,pin)==path
    path.write_text('other')
    with pytest.raises(ValueError):
        run.checked(path,pin)


def test_original_points_checked_in_issued_order():
    from scripts import five_expected_rank_run as run
    labels=['name'+str(i) for i in range(353)]+['support',*model.METHODS]
    names=model.field(labels)[0]
    keys=run.prior_indices(labels,names)
    assert [names[i] for i in keys]==model.field(labels[:353])[0]+['support']
    points=np.array([[.4,.8],[.8,.4]])
    row=[('A','control',.8,.4)]
    assert run.verify_points(iter(row),'A',['candidate','control'],[1],points)==0.
    with pytest.raises(ValueError):
        run.verify_points(iter(row),'A',['candidate','control'],[1],points*2)


def test_reference_resampling_with_known_reselected_winners():
    from scripts import five_expected_rank_run as run
    if not (run.BASE/'2026-12-18-five-support'/'frozen.sha256').exists():
        pytest.skip('External study 506 program is offline')
    fast=run.load_module(run.release("support","frozen")("fast.py"),run.FAST)
    # Positive mean against both competitors, one wins if the first donor is omitted.
    x=np.array([[4.,2.,.5],[1.,2.,.5],[1.,3.,.5]])
    rng=np.random.default_rng(831)
    w=rng.multinomial(3,np.full(3,1/3),size=16384)
    margins=(w@x[:,:2]).min(1)/3-.5
    i,j=np.triu_indices(3,1)
    direct=np.minimum(x[i,0]+x[j,0],x[i,1]+x[j,1])/2-.5
    row=fast.contrast(x,['a','b','expected_full'],protocol=831)
    np.testing.assert_allclose(row['interval97_5'],np.quantile(margins,[.0125,.9875]))
    np.testing.assert_allclose(row['leave_one_gain'],direct[::-1])
