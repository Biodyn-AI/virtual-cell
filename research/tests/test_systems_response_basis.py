import numpy as np
import pytest
import torch

from vhcell import systems_response_basis as model
from vhcell import systems_cis_dynamics as cis


def test_pulses_keep_physical_mass_and_do_not_look_forward():
    p = np.array([3., 10., 240./np.log(2)])
    h = np.array([20., 60., 240.])
    t = np.array([0., 15., 20., 90., 300., 1440., 15.])
    k = model.pulses(p,h,t)
    assert k.shape == (3,7,4) and np.all(k>=0.)
    assert not k[:,:3,1:].any() and not k[:,:5,3].any()
    np.testing.assert_array_equal(k[:,1],k[:,-1])
    for j,time in enumerate(t):
        np.testing.assert_allclose(k[:,j].sum(1),cis.step(time,1/p,np.log(2.)/h),atol=2e-15)
    for arg in (np.array([-1]),np.array([np.nan])):
        with pytest.raises(ValueError):
            model.pulses(p,h,arg)


def test_pulses_match_earlier_exact_solver_on_a_refined_clock():
    grid = np.array([10.,20.,40.,80.,90.,360.,600.])
    p,h = np.array([10.]),np.array([60.])
    k = cis.transport(p,h,np.zeros(len(grid)),grid)
    expected = np.stack([k[:,:,sl].sum(2) for sl in (slice(2),slice(2,4),slice(4,6),slice(6,7))],2)
    np.testing.assert_allclose(model.pulses(p,h,grid),expected,atol=1.e-14)


def test_profile_preserves_zeros_and_masks_and_log_scale():
    x = np.array([[0.,3.,np.nan],[np.nan]*3,[1.,7.,np.nan]])
    summary,residual = model.profile(x)
    np.testing.assert_allclose(summary[0],[np.log(2.),np.log(2.),.5,2/3])
    np.testing.assert_allclose(residual[0],residual[2],equal_nan=True)
    assert np.isnan(residual[1]).all() and summary[1,-1]==0.
    with pytest.raises(ValueError):
        model.profile(-x)
    with pytest.raises(ValueError):
        model.profile(np.array([[np.inf,0.]]))


def test_permutation_cannot_cross_chromosome_or_availability_boundaries():
    train = np.arange(60)<30
    summary = np.ones((60,8))
    summary[::2,3] = 0.
    summary[::2,0] = np.nan
    summary[::3,4] = 7.
    ids = model.permutation(summary,train)
    assert (ids!=np.arange(60)).any()
    np.testing.assert_equal(train[ids],train)
    np.testing.assert_array_equal(np.sort(ids),np.arange(60))
    np.testing.assert_equal(summary[ids],summary)


def test_production_exhibits_series_resets_and_sharing():
    # The first three study IDs share early responses. Late series use only their own amplitudes.
    drive = torch.zeros(2,7,4)
    drive[:,0,0] = 1.
    drive[:,2,1] = 2.
    ids = torch.tensor([0,1,1,2,3,4,5])
    k = torch.zeros(2,7,4)
    k[:,:,0] = .5
    k[:,2,1] = .1
    shared = model.integrate(drive,k,ids,True)
    own = model.integrate(drive,k,ids,False)
    torch.testing.assert_close(shared[:,0],shared[:,3])
    assert (shared[:,0]>0).all() and (shared[:,2]>shared[:,1]).all()
    assert not shared[:,4:].any() and not own[:,:2].any()
    assert (own[:,2]>0).all() and not own[:,3:].any()
    assert torch.isfinite(shared).all()


def test_masked_fit_repeatable_and_leaking_target_rejected():
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    n = 64
    train = np.arange(n)<48
    y = rng.normal(size=(n,17))
    y[~train] = np.nan
    y[4,1] = np.nan
    def block(d):
        return rng.random((n,d))
    series = np.repeat(np.arange(6),[5,3,5,2,1,1])
    base = cis.Inputs(block(4),block(3),block(3),block(3),block(1).ravel()+1,
                      block(1).ravel()+2,series,np.arange(1,18))
    profiles = block(7),block(5)
    features = block(16),block(19),rng.poisson(1,(n,3,64)),rng.poisson(1,(n,5,16))
    def run():
        return model.fit(base,features,profiles,y,train,seeds=(7,),epochs=1,trees=2)
    first,second = run(),run()
    assert tuple(first)==model.NEW and set(first)==set(second)
    for key,v in first.items():
        assert v.shape==(16,17) and np.isfinite(v).all()
        np.testing.assert_allclose(v,second[key],atol=1e-8)
    y[-1,0] = 0.
    with pytest.raises(ValueError,match='held'):
        run()


def test_stack_uses_specified_inner_estimates():
    rng = np.random.default_rng(553)
    y = rng.normal(size=(51,3))
    base = {k:rng.normal(size=(6,3)) for k in model.BASE}
    inner = {k:rng.normal(size=y.shape) for k in model.BASE}
    inner['basis_net'] = y
    forecasts,weights,diagnostics = model.combine(base,inner,y)
    assert tuple(forecasts)==model.NAMES and 'basis' in forecasts
    for name,members in model.stacks().items():
        w = np.array(weights[name])
        np.testing.assert_allclose(w.sum(0),1.)
        np.testing.assert_allclose(forecasts[name],sum(w[i]*base[m] for i,m in enumerate(members)))
        assert (w>=0.).all() and diagnostics[name]['max_gap']<=1.e-5
    assert min(weights['basis'][0])>.98
    assert 'basis_net' not in model.stacks()['basis_conventional']


def test_missing_context_and_observed_mean_remain_distinguishable():
    x = np.array([[0.,2.],[0.,np.nan],[0.,2.],[0.,np.nan],[0.,np.nan]])
    train = np.array([True,True,True,True,False])
    z = model.context_features(x,train)
    assert z.shape==(5,4) and z[1,1]==z[0,1]==0.
    assert z[1,3]!=z[0,3]
    x[-1,:] = 50.
    np.testing.assert_equal(z[train],model.context_features(x,train)[train])
