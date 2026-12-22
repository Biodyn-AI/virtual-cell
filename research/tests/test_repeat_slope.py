"""Generated panels and algebraic checks only."""
import numpy as np
import pytest

from scripts import repeat_slope as slope


def test_seven_visible_marker_depth_and_deleted_fold_variance():
    r = np.linspace(0,3,128)
    x = np.expm1(r[:,None]+np.arange(7)[None,:]*.02)
    d,q = slope.depth(x,np.stack([x[0],x[-1]*100]))
    np.testing.assert_allclose(d,(r-r.mean())/r.std(),atol=1.e-14)
    np.testing.assert_allclose(q,[d.min(),d.max()])
    values = d[:,None]*np.linspace(-2,1,6)+np.sin(r[:,None])
    errors = np.broadcast_to(values[...,None]/slope.WIDTHS.sum(),(128,6,64))
    beta,var = slope.coefficients(d,errors)
    def fitted(use):
        return np.linalg.lstsq(np.c_[np.ones(len(use)),d[use]],values[use],rcond=None)[0][1]
    expected = [fitted(np.flatnonzero(np.arange(128)//16!=j)) for j in range(8)]
    np.testing.assert_allclose(beta,fitted(np.arange(128)),atol=1.e-14)
    np.testing.assert_allclose(var,7*np.var(expected,axis=0),atol=1.e-14)
    constant = slope.coefficients(np.zeros(128),errors)
    np.testing.assert_array_equal(constant,np.zeros((2,6)))


def test_variance_shrinkage_and_equal_site_step():
    def moments(n,beta,noise,xy):
        return np.broadcast_to(np.array([beta,noise,xy,1.])[None,:,None],(n,4,6))
    groups = {'Newcastle':moments(3,2,2,.75),'MGB':moments(12,1,1,.25)}
    fitted = slope.fit(groups)
    diagnostic = slope.diagnosis(groups)
    np.testing.assert_array_equal(diagnostic['slope_second_moment'],np.full(6,2.5))
    np.testing.assert_array_equal(diagnostic['jackknife_variance'],np.full(6,1.5))
    assert diagnostic['unconstrained_step']==pytest.approx(.5)
    np.testing.assert_allclose(fitted['prior'],1.)
    assert fitted['global_step']==pytest.approx(.5)
    assert fitted['shrunk_step']==pytest.approx(1.)
    base = np.full((2,6,64),.25)
    delta = np.full_like(base,.6)
    forecasts = slope.variants(base,delta,np.full(6,3.),fitted)
    np.testing.assert_allclose(forecasts['unchanged'],.25)
    np.testing.assert_allclose(forecasts['raw'],.85)
    np.testing.assert_allclose(forecasts['global'],.55)
    np.testing.assert_allclose(forecasts['shrunk'],.4)
    bad = dict(groups,Chongqing=groups['Newcastle'])
    with pytest.raises(ValueError):
        slope.fit(bad)


def test_projected_predictions_and_orthogonal_score_components():
    rng = np.random.default_rng(42)
    base = np.sort(rng.random((64,6,64)),axis=-1)
    delta = rng.normal(size=base.shape)*.05
    y = rng.integers(0,50,(64,6))
    fitted = dict(prior=[.05]*6,global_step=.1,shrunk_step=.5)
    for cdf in slope.variants(base,delta,np.ones(6),fitted).values():
        assert cdf.min()>=0 and cdf.max()<=1 and np.diff(cdf).min()>=0
        parts = slope.components(cdf,y,np.repeat([0,2,3,4],16))
        actual = np.square(cdf.astype(float)-(y[...,None]<=slope.GRID[:-1]))@slope.WIDTHS
        np.testing.assert_allclose(parts.sum(0),actual.mean(0),atol=1.e-13)


def test_repeated_references_have_identical_disjoint_queries():
    x = np.broadcast_to(np.arange(896)[:,None],(896,7))
    y = x[:,:6]+1000
    sample = dict(x=x[:128],y=y[:128],query=x[128:])
    blocks = list(slope.partitions(sample,y[128:]))
    assert len(blocks)==3
    for j,(packet,outcome) in enumerate(blocks):
        np.testing.assert_array_equal(packet['x'],x[128*j:128*j+128])
        np.testing.assert_array_equal(packet['y'],y[128*j:128*j+128])
        np.testing.assert_array_equal(packet['query'],x[384:])
        np.testing.assert_array_equal(outcome,y[384:])


def test_sampled_donor_contrast():
    old,new = np.array([.5,.4,.35]),np.array([.45,.42,.3])
    counts = np.random.default_rng(713).multinomial(3,[1/3]*3,512)
    stats = slope.contrast(new,old,counts)
    gains = counts@(old-new)/3
    np.testing.assert_allclose(stats['interval97_5'],np.quantile(gains,[.0125,.9875]))
    pct = 100*gains/(counts@old/3)
    np.testing.assert_allclose(stats['percent_interval97_5'],np.quantile(pct,[.0125,.9875]))


def test_zero_prior_gate_and_report_preserves_donor_contrasts():
    rows = np.broadcast_to(np.array([.05,.8,.2,1.])[None,:,None],(3,4,6))
    fit = slope.fit(dict(Newcastle=rows,MGB=rows))
    np.testing.assert_array_equal(fit['prior'],np.zeros(6))
    assert fit['shrunk_step']==0.
    np.testing.assert_array_equal(slope.reliability(fit['prior'],np.zeros(6)),np.zeros(6))
    rng = np.random.default_rng(42)
    parts = rng.random((15,4,3,6))
    counts = rng.multinomial(15,np.ones(15)/15,1024)
    report = slope.summary(parts,counts)
    expected = (parts[:,0]-parts[:,3]).sum(1).mean()
    assert report['contrasts']['shrunk']['gain']==pytest.approx(expected)
    assert sum(report['gain_components'].values())==pytest.approx(expected)
    assert np.mean(list(report['gain_per_marker'].values()))==pytest.approx(expected)
    assert sum(report['raw_gain_components'].values())==pytest.approx(report['contrasts']['raw']['gain'])
