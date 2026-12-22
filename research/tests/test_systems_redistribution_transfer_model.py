"""A scalar oracle for the cross-gene control decomposition and intervention checks."""
import numpy as np
import pytest
import torch

from vhcell import systems_redistribution_transfer_model as model


def fixture():
    rng = np.random.default_rng(38)
    n = 160
    attrs = [rng.normal(size=(n,p)) for p in (12,9)]
    g = np.arange(n)%4
    x = rng.normal(size=(n,6))
    x[:,1] = x[:,0]-.2*attrs[0][:,1]-.1*rng.normal(size=n)
    x[:,2] = x[:,0]-x[:,1]
    x[:,3:5] = x[:,0:2]>-1.
    x[:,5] = 0.
    return attrs,x,g


def test_exclusion_regression_matches_augmented_scalar_lstsq():
    attrs,x,g = fixture()
    xmat = attrs[0]
    out = model.project(xmat,x[:,:2],g,penalty=3.25)
    for k in range(4):
        rows = g!=k
        p = xmat.shape[1]
        a = np.vstack((xmat[rows],np.eye(p)*np.sqrt(3.25)))
        for j in range(2):
            b = np.r_[x[rows,j],np.zeros(p)]
            raw = np.linalg.lstsq(a,b,rcond=None)[0]
            np.testing.assert_allclose(out[~rows,j],xmat[~rows]@raw,atol=2.e-12)
        changed = x.copy()
        changed[~rows,:2] += 500
        again = model.project(xmat,changed[:,:2],g,penalty=3.25)
        np.testing.assert_array_equal(out[~rows],again[~rows])
    assert not model.project(xmat[:,:0],x[:,:2],g).any()


def test_dispersion_is_fitted_outside_each_fold():
    _,x,g = fixture()
    center,spread = model.calibrate(x,g)
    assert np.isfinite(center).all() and (spread>=.12).all()
    for k in range(4):
        changed = x.copy()
        changed[g==k,2] += 20
        c,s = model.calibrate(changed,g)
        np.testing.assert_array_equal(c[g==k],center[g==k])
        np.testing.assert_array_equal(s[g==k],spread[g==k])
    x[:] = 0
    center,spread = model.calibrate(x,g)
    assert not center.any() and (spread==.12).all()


@pytest.mark.parametrize('which,key',[(0,'no_sequence'),(1,'no_atlas')])
def test_ablation_and_full_assay_separation(which,key):
    attrs,x,g = fixture()
    altered = list(attrs)
    altered[which] = attrs[which]**2
    for level in ('assay',key):
        np.testing.assert_array_equal(model.basis(attrs,level),model.basis(altered,level))
    full = model.basis(attrs,'full')
    permuted = model.basis(attrs,'permuted')
    np.testing.assert_array_equal(permuted,full[np.random.default_rng(822).permutation(len(full))])
    assert not np.array_equal(permuted,full)
    feats,width,diagnostics = model.descriptor(x,g,full)
    assert len(feats)==len(x)==len(width) and np.isfinite(diagnostics).all()
    assert not np.array_equal(feats,model.descriptor(x,g,permuted)[0])


def test_library_matching_is_independent_of_outcomes():
    library = np.zeros(5)
    sources = np.zeros((6,5))
    for task,start in [('drug',4),('state',0)]:
        w,prior,uniform = model.weights(library,sources,task)
        np.testing.assert_array_equal(w,prior)
        np.testing.assert_allclose(uniform,np.full(6,1./6))
        assert np.isclose(prior[start:start+2].sum(),2./3)
        perturbed = sources.copy()
        perturbed[start] = 7.
        different,keep,_ = model.weights(library,perturbed,task)
        assert np.isclose(different.sum(),1.) and different[start]<w[start]
        np.testing.assert_array_equal(keep,prior)
    with pytest.raises(ValueError):
        model.weights(library,sources,'different')


def test_train_restore_and_unseen_query(tmp_path):
    torch.set_num_threads(1)
    rng = np.random.default_rng(50)
    attrs,x,g = fixture()
    pca = model.basis(attrs,'full')
    obs = []
    for r in (2,4,2,4,3,3):
        views = np.stack([x*i for i in np.linspace(.8,1.,r)],axis=1)
        y = rng.normal(size=(len(x),r,5))
        y[:,:,4] = y[:,:,3]-y[:,:,0]
        obs.append((np.arange(len(x)),g,views,y))
    keys = dict(seeds=(822,),epochs=1,budget=128)
    fitted = model.fit(obs,pca,'full',**keys)
    replay = model.fit(obs,pca,'full',**keys)
    f = tmp_path/'network.pt'
    torch.save(fitted,f)
    query = model.descriptor(x,g,pca)
    preds = model.predict(fitted,query,'state')
    assert preds.shape==(3,len(x)) and np.isfinite(preds).all()
    for state in [replay,torch.load(f,weights_only=True)]:
        np.testing.assert_array_equal(preds,model.predict(state,query,'state'))
    altered = model.fit([(a,b,c,d*1.5) for a,b,c,d in obs],pca,'full',**keys)
    np.testing.assert_array_equal(fitted['fingerprints'].numpy(),altered['fingerprints'].numpy())
    assert not np.array_equal(preds,model.predict(altered,query,'state'))
    with pytest.raises(ValueError):
        model.descriptor(np.stack([x,x],axis=1),g,pca)


def test_synthetic_transfer_all_modes_and_no_other_rotation():
    from scripts import systems_redistribution_transfer_model as run
    attrs,x,g = fixture()
    rng = np.random.default_rng(116)
    obs = []
    for r in (2,4,2,4,3,3):
        labels = rng.normal(size=(len(g),r,5))
        obs.append((np.arange(len(g)),g,np.repeat(x[:,None],r,axis=1),labels))
    states = {}
    for mode in model.MODES:
        pca = model.basis(attrs,mode)
        states[mode] = (pca,model.fit(obs,pca,mode,seeds=(822,),epochs=1,budget=128))
    raw = rng.integers(0,100,(len(g),2,2,3))
    def apply():
        return run.query(states,np.arange(len(g)),g,raw[:,0,:,0],.1,'state')
    primary = apply()
    assert primary.shape==(8,len(g)) and np.isfinite(primary).all()
    raw[:,1] = -1
    raw[:,0,:,1:] = 99999
    np.testing.assert_array_equal(primary,apply())
    with pytest.raises(ValueError):
        run.query(states,np.arange(len(g)),g,raw[:,0],.1,'drug')
