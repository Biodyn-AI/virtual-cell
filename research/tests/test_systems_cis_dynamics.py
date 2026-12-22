"""Checks for exact precursor transport and held-chromosome response prediction."""
import numpy as np
from scipy.linalg import expm
import pytest
from vhcell import systems_cis_dynamics as dyn


def test_two_stage_solution_and_reset():
    tx = np.array([3.,14.,20.,45.])
    decay = np.log(2.)*np.array([3.,14.000000000001,240.,5.])
    times = np.array([10,12,100,10])
    kernel = dyn.transport(tx,decay,np.array(list('AAAB')),times)
    drive = np.array([1.7,.1,3.,.6])
    values = 1.+kernel@(drive-1.)
    for i,(process,half) in enumerate(zip(tx,decay,strict=True)):
        a,b = 1./process,np.log(2.)/half
        for j,t in enumerate(times):
            if j in (0,3):
                state = np.ones(3)
                begin = 0
            else:
                begin = times[j-1]
            mat = np.array([[-a,0.,a*drive[j]],[b,-b,0.],[0.,0.,0.]])
            state = expm((t-begin)*mat)@state
            assert values[i,j]==pytest.approx(state[1],abs=2.e-11)
    assert (kernel>=0).all() and (kernel.sum(-1)<=1.+1.e-12).all()
    np.testing.assert_array_equal(kernel[:,3,:3],0.)
    np.testing.assert_array_equal(1.+kernel@np.zeros(4),1.)


def test_coarse_and_fine_exactly_agree():
    a,b = np.array([5.,10.]),np.array([5.,150.])
    k = dyn.transport(a,b,np.array(['x']),np.array([300.]))
    split = dyn.transport(a,b,np.array(['x','x','x']),np.array([5.,100.,300.]))
    np.testing.assert_allclose(k[:,0,0],split[:,2].sum(-1),atol=1.e-13)
    for t in [[5,5],[0,20],[8,7]]:
        with pytest.raises(ValueError):
            dyn.transport(a,b,np.array(['x','x']),np.array(t))


def test_feature_training_and_block_shuffle():
    x = np.arange(60.).reshape(20,3)
    train = np.arange(20)<15
    x[1,2] = np.nan
    x[train,1] = np.nan
    a = dyn.standard(x,train)
    x[~train] = 100000.
    b = dyn.standard(x,train)
    np.testing.assert_equal(a[train],b[train])
    assert np.isfinite(a).all() and np.isfinite(b).all()
    f = np.eye(20)
    order = dyn.shuffle_order(f,train,55)
    np.testing.assert_equal(np.sort(order),np.arange(len(f)))
    np.testing.assert_equal(train[order],train)
    assert np.sum(order!=np.arange(20))>=12


def test_component_of_constant_binding_is_removed():
    train = np.arange(100)<80
    x = np.arange(100.)[:,None]/100.
    f = np.column_stack((x,2.*x,np.ones_like(x)))
    r = dyn.residualize(f,x,train,penalty=1.e-7)
    # A finite penalty leaves exactly the ridge shrinkage of each centered slope.
    centered = x-x[train].mean()
    retained = 1.e-7/(np.mean(centered[train]**2)+1.e-7)
    np.testing.assert_allclose(r,centered*np.array([1.,2.,0.])*retained,atol=1.e-13)
    np.testing.assert_allclose(dyn.residualize(f,x,train,penalty=0.),0.,atol=1.e-13)
    f[~train] = 50.
    np.testing.assert_allclose(dyn.residualize(f,x,train,penalty=1.e-7)[train],r[train])


def test_inner_training_excludes_all_outer_and_validation_labels():
    fold = np.repeat(np.arange(4),6)
    y = np.arange(72.).reshape(24,3)
    y[3,1] = np.nan
    masked = dyn.masked(y,fold,(0,3))
    assert np.isnan(masked[np.isin(fold,[0,3])]).all()
    np.testing.assert_equal(y[6:18],masked[6:18])
    with pytest.raises(ValueError):
        dyn.masked(y,fold,(0,0))


def test_robust_calibration_reduces_error_and_handles_ties():
    rng = np.random.default_rng(16)
    y = rng.normal(size=(100,3))
    p = np.stack((.97*y,.2*y,-y))
    y[::3,1] = np.nan
    weights = dyn.calibrate(p,y)
    assert (weights>=0).all() and weights.shape==(3,3)
    np.testing.assert_allclose(weights.sum(0),1.,atol=1.e-8)
    assert np.min(weights[0])>.90
    np.testing.assert_allclose(dyn.calibrate(np.ones_like(p),y),1./3,atol=1.e-6)
    with pytest.raises(ValueError):
        dyn.calibrate(p,np.full_like(y,np.nan))


def sample():
    rng = np.random.default_rng(211)
    n = 160
    design = dyn.Inputs(rng.normal(size=(n,9)),rng.integers(0,2,size=(n,18)).astype(float),
                         rng.integers(0,2,size=(n,18)).astype(float),
                         rng.integers(0,2,size=(n,18)).astype(float),
                         np.ones(n)*12.,np.ones(n)*240.,np.array(['a','a','b']),np.array([20,70,100]))
    y = rng.normal(size=(n,3))
    y[1::4,1] = np.nan
    return design,y


def test_reproducibility_and_controls():
    design,y = sample()
    train = np.arange(len(y))<100
    y[~train] = np.nan
    p = dyn.fit(design,y,train,seeds=(1,),epochs=2,trees=2)
    again = dyn.fit(design,y,train,seeds=(1,),epochs=2,trees=2)
    assert list(p)==list(dyn.BASE)
    for k in p:
        np.testing.assert_equal(p[k],again[k])
        assert p[k].shape==(60,3) and np.isfinite(p[k]).all()
    for k in dyn.VARIANTS[1:]:
        assert np.max(abs(p['coupled']-p[k]))>1.e-6
    np.testing.assert_allclose(p['zero'],0.)
    np.testing.assert_allclose(p['median'],np.tile(np.nanmedian(y,0),(60,1)))
    y[-1,0] = 1.
    with pytest.raises(ValueError):
        dyn.fit(design,y,train,seeds=(1,),epochs=1,trees=1)


def test_nested_combination_never_uses_held_values():
    rng = np.random.default_rng(18)
    y = rng.normal(size=(90,2))
    base = {k:rng.normal(size=(32,2)) for k in dyn.BASE}
    cross = {k:rng.normal(size=(90,2)) for k in dyn.BASE}
    pred,weights = dyn.combine(base,cross,y)
    assert list(pred)==list(dyn.NAMES)
    assert 'cis' in weights and 'conventional' in weights
    for name in weights:
        w = weights[name]
        assert len(w)==len(dyn.stacks()[name])
        check = sum(np.array(row)*base[k] for k,row in zip(dyn.stacks()[name],w,strict=True))
        np.testing.assert_allclose(pred[name],check)
        assert np.isfinite(pred[name]).all()


def test_simplex_certificate_exposes_convergence():
    rng = np.random.default_rng(128)
    y = rng.normal(size=(350,5))
    p = rng.normal(size=(4,350,5))
    y[41:100,1] = np.nan
    summary = {}
    w = dyn.calibrate(p,y,summary)
    assert 0.<=summary['max_gap']<1.e-5
    assert summary['iterations']>=1
    assert w.min()>=0 and np.isfinite(w).all()


def test_excluded_inner_group_cannot_affect_any_component():
    design,y = sample()
    fold = np.repeat([0,1,2,3],40)
    train = (fold==1)|(fold==3)
    p = dyn.fit(design,dyn.masked(y,fold,(0,2)),train,seeds=(3,),epochs=1,trees=2)
    y[~train] = 100000.
    changed = dyn.fit(design,dyn.masked(y,fold,(0,2)),train,seeds=(3,),epochs=1,trees=2)
    for k in dyn.BASE:
        np.testing.assert_equal(p[k],changed[k])
