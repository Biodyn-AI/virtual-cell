"""Small synthetic checks, independent of the study and its models."""
import itertools
import numpy as np
import pytest

from scripts.repeat_surface_confirmation_replay import (
    ALPHA, columns, grouped, marker_losses, resample, shuffled_scores, verify,
)


def test_nominee_last_and_pairs_exclude_nominee():
    grid = np.array([0,2,7,30])
    y = np.array([[30,7],[0,2],[5,33]])
    f = np.sort(np.random.default_rng(42).random((5,3,2,3)),axis=-1).astype('float32')
    names = ['a','b','c','d','proposal']
    assert columns(names)==['a','b','c','d','a+b','a+c','a+d','b+c','b+d','c+d','proposal']
    original = list(f.astype(float))
    explicit = original[:-1]+[(u+v)/2 for u,v in itertools.combinations(original[:-1],2)]+original[-1:]
    truth = y[...,None] <= grid[:-1]
    expected = [(((p-truth)**2) @ np.diff(np.log1p(grid))).mean(0) for p in explicit]
    np.testing.assert_allclose(marker_losses(f,y,grid),np.asarray(expected).T,atol=1e-13)
    assert len(columns([str(i) for i in range(65)]))==2081


def test_independent_permutation_direction_including_grid_overflow():
    grid = np.array([0,1,8,20])
    observed = np.array([[20,0],[1,30],[2,1],[0,0]])
    f = np.sort(np.random.default_rng(0).random((4,2,3)),axis=-1)
    rng = np.random.default_rng(52)
    orders = rng.permuted(np.broadcast_to(np.arange(4),(1000,4)),axis=1)
    expected = [(((f-(observed[p,:,None]<=grid[:-1]))**2)@np.diff(np.log1p(grid))).mean()
                for p in orders]
    np.testing.assert_allclose(shuffled_scores(f,observed,grid,np.random.default_rng(52)),expected)


def test_group_mean_and_two_site_resampling_recompute_all_rival_margins():
    donor = np.array([[.4,.2,.3],[.1,.7,.3],[.3,.1,.3],[.1,.5,.3]])
    scores = grouped(donor,['p1','p2','p3','p3'])
    np.testing.assert_allclose(scores,[[.4,.2,.3],[.1,.7,.3],[.2,.3,.3]])
    names = ['left','right','nominee']
    draws = 2048
    counts = np.random.default_rng(208).multinomial(3,[1/3]*3,draws)
    indices = np.repeat(np.tile(np.arange(3),draws),counts.ravel()).reshape(draws,3)
    sample = scores[indices].mean(1)
    rival = sample[:,:-1].min(1)
    delta = rival-sample[:,-1]
    actual = resample(scores,names,draws)
    assert actual['winner']=='left' and actual['rank']==2
    assert actual['serial_alpha']==ALPHA==.05/(208*209)
    np.testing.assert_allclose(actual['interval97_5'],np.quantile(delta,[.0125,.9875]),atol=1e-14)
    np.testing.assert_allclose(actual['percent_uncertainty']['interval97_5'],
                               np.percentile(100*delta/rival,[1.25,98.75]),atol=1e-12)
    verify(scores,names,actual,draws)
    with pytest.raises(AssertionError):
        verify(scores,names,{**actual,'interval97_5':[.2,.4]},draws)


def test_fixed_intervals_and_serial_bound_are_checked():
    names = ['left','right','nominee']
    scores = np.random.default_rng(42).uniform(.05,.4,size=(34,3))
    draws = 1024
    reference = resample(scores,names,draws)
    samples = np.random.default_rng(208).multinomial(34,[1/34]*34,draws) @ scores / 34
    fixed = {}
    for j,key in enumerate(names[:2]):
        delta = samples[:,j]-samples[:,2]
        fixed[key] = dict(loss=scores[:,j].mean(),gain=scores[:,j].mean()-scores[:,2].mean(),
                          interval95=np.quantile(delta,[.025,.975]),
                          interval97_5=np.quantile(delta,[.0125,.9875]),
                          interval99_375=np.quantile(delta,[.003125,.996875]))
    reference['every_fixed_rival'] = fixed
    verify(scores,names,reference,draws,detailed=True)
    with pytest.raises(AssertionError):
        verify(scores,names,{**reference,'serial_bootstrap_lower':1},draws,detailed=True)
    fixed['right']['interval97_5'] = [-1.,1.]
    with pytest.raises(AssertionError):
        verify(scores,names,reference,draws,detailed=True)
