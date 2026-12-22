"""Incomplete multivariate inference, panel scales and synthetic prediction."""
import numpy as np
import pytest
import torch

from vhcell import systems_decay_latent as model
from vhcell.systems_decay_inference import design


def test_posterior_matches_full_gaussian_conditional():
    rng = np.random.default_rng(42)
    a = np.array([.7,.9,.8,.2])
    d = 1.-a*a
    z = rng.normal(size=(16,4))
    z[np.array([list(map(int,f'{i:04b}')) for i in range(16)],bool)] = np.nan
    mean,var = model.posterior(z,a,d)
    expected = []
    for row in z:
        ok = np.isfinite(row)
        s = np.outer(a[ok],a[ok])+np.diag(d[ok])
        slope = np.linalg.solve(s,a[ok])
        expected.append([slope@row[ok],1.-slope@a[ok]])
    np.testing.assert_allclose(np.column_stack((mean,var)),expected,atol=1.e-13)


def test_one_em_step_and_correlated_recovery():
    rng = np.random.default_rng(123)
    a = np.array([.73,.86,.75,.22])
    q = rng.normal(size=(3000,1))*a+rng.normal(size=(3000,4))*np.sqrt(1.-a*a)
    q[rng.random(size=q.shape)<.2] = np.nan
    q[np.isnan(q).all(1),0] = 0.
    m,v = model.posterior(q,a,1.-a*a)
    new,residual = model.maximize(q,m,v)
    for k in range(4):
        ok = np.isfinite(q[:,k])
        slope = np.sum(m[ok]*q[ok,k])/np.sum(v[ok]+m[ok]**2)
        assert new[k]==pytest.approx(slope)
        assert residual[k]==pytest.approx(np.mean((q[ok,k]-slope*m[ok])**2+slope*slope*v[ok]))
    fit,noise = model.factor(q)
    np.testing.assert_allclose(fit,a,atol=.055)
    assert np.min(noise)>=.05


def test_scales_and_missing_values():
    y = np.array([[0.,2.,3.,1.],[4.,5.,3.,2.],[10.,8.,3.,3.],[10.,np.nan,3.,4.]])
    for method in ('normal','linear'):
        z,scale = model.transform(y,method)
        np.testing.assert_equal(np.isfinite(z),np.isfinite(y))
        np.testing.assert_allclose(model.inverse(z,scale),y,atol=1.e-13)
        alt,reference = model.transform(y*5+13,method)
        np.testing.assert_allclose(z,alt,atol=1.e-13)
        np.testing.assert_allclose(model.inverse(z,reference),5*y+13,atol=1.e-13)


def test_tiny_and_blind():
    torch.set_num_threads(1)
    rng = np.random.default_rng(742)
    n = 120
    mask = np.arange(n)%4==2
    raw = [rng.random((n,*size)) for size in [(16,),(19,),(3,64),(5,16)]]
    for part in raw:
        part[6] = np.nan
    x = design(*raw,~mask)
    y = rng.normal(size=(n,4))
    y[mask] = np.nan
    y[::3,0] = np.nan
    y[::5,1:] = np.nan
    def trial():
        return model.fit(x,mask,y,epochs=1,seeds=(742,),trees=2)
    a,report = trial()
    assert a.shape==(len(model.NAMES),mask.sum(),4)
    assert np.isfinite(a).all() and len(report['loading'])==4
    np.testing.assert_equal(trial()[0],a)
    y[6,1] = 0.
    with pytest.raises(ValueError):
        trial()
