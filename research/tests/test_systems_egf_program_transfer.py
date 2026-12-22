import numpy as np
import pytest
import torch
from scipy import sparse
from vhcell import systems_egf_program_transfer as model


def sample():
    rng = np.random.default_rng(42)
    n = 190
    train = np.arange(n)<160
    ref = {k:rng.uniform(1,20,(n,7)) for k in ('rma','spread','variability')}
    ref.update(probe_count=np.ones(n),standard_count=np.ones(n),
               tissues=np.array(['mammary gland']+list('abcdef')))
    ref['rma'][0] = np.nan
    g = [sparse.csr_matrix(rng.integers(-1,2,(n,20),dtype=np.int8)) for _ in range(3)]
    y = rng.normal(0,.01,(n,3))
    y[~train] = y[:4,1] = np.nan
    return train,ref,g,y


def test_platform_and_process_transform_use_only_training_genes_for_scaling():
    train,ref,maps,_ = sample()
    position = np.linspace(.1,.9,len(train))
    features = model.platform(ref,train,position)
    z = model.membership(maps,train)
    assert np.isfinite(features).all()
    ref['rma'][~train] *= 400
    maps[0] = maps[0].multiply(train[:,None]).tocsr()
    np.testing.assert_equal(model.platform(ref,train,position)[train],features[train])
    for a,b in zip(z,model.membership(maps,train),strict=True):
        np.testing.assert_equal(a[train].toarray(),b[train].toarray())


def test_sparse_ridge_matches_direct_solution_and_has_signed_effects():
    train,_,maps,y = sample()
    z = model.membership(maps,train)[2]
    x = z.toarray()
    b = y[train,0]
    direct = x[~train]@np.linalg.solve(x[train].T@x[train]+2*np.eye(x.shape[1]),x[train].T@b)
    np.testing.assert_allclose(model.sparse_ridge(z,train,~train,b,2.),direct,atol=1.e-7)
    assert z.dtype==np.float64 and z.min()<0 and np.abs(direct).max()>0


def test_masks_and_independent_source_removal():
    train,ref,maps,y = sample()
    array = model.platform(ref,train,np.linspace(0,1,len(train)))
    first = model.estimate(array,maps,train,y)
    assert first.shape==(6,30,3) and np.isfinite(first).all()
    y[15,2] += .2
    new = model.estimate(array,[m*0 for m in maps],train,y)
    np.testing.assert_equal(new[-2:,:,:2],first[-2:,:,:2])
    different = model.estimate(array*0,maps,train,y)
    np.testing.assert_equal(different[:4,:,:2],first[:4,:,:2])
    y[-1,0] = 0.
    with pytest.raises(ValueError):
        model.estimate(array,maps,train,y)


def test_separate_calibration_ablations_and_fixed_nomination():
    torch.set_num_threads(1)
    rng = np.random.default_rng(13)
    train = np.arange(100)<80
    p = rng.normal(0,.02,(100,21,3))
    bio = rng.normal(size=(100,6))
    platform = rng.normal(size=(100,5))
    y = rng.normal(0,.02,80)
    def fitted():
        return dict(zip(model.STACKS,model.combine(p,bio,platform,train,y,0,seeds=(17,),epochs=1),strict=True))
    ref = fitted()
    expected = .4*ref['center']+.2*(ref['quantiles']+ref['boost']+ref['linear'])
    np.testing.assert_allclose(ref['integrated'],expected,atol=1.e-8)
    p[:,15:19] = 0.
    no_go = fitted()
    np.testing.assert_equal(ref['no_go'],no_go['no_go'])
    assert not np.array_equal(ref['integrated'],no_go['integrated'])
    platform *= 0.
    p[:,19:] = 0.
    none = fitted()
    np.testing.assert_equal(no_go['no_array'],none['no_array'])
    np.testing.assert_equal(ref['neither'],none['neither'])
    with pytest.raises(ValueError):
        model.combine(p,bio,platform,train,np.zeros(100),0)


def test_identical_exclusions_required_for_every_blend_component():
    from scripts import systems_egf_program_transfer as issue

    assert len(set(issue.BASE))==len(issue.BASE)
    fold = np.repeat(np.arange(4),4)
    parts,labels = {},{}
    for k in range(1,4):
        ids = np.flatnonzero(np.isin(fold,[0,k]))
        parts['0'+str(k)] = dict(ids=ids,pred=np.tile(ids[None,:,None],(21,1,3)))
        labels[k] = dict(test=ids[4:],y=ids[4:]/100.)
    rows,x,y = issue.calibration(fold,0,parts,labels)
    np.testing.assert_equal(rows,np.arange(4,16))
    np.testing.assert_equal(x[:,20,2],rows)
    np.testing.assert_equal(y,rows/100.)
    parts['02']['ids'][2] = 4
    with pytest.raises(ValueError):
        issue.calibration(fold,0,parts,labels)
