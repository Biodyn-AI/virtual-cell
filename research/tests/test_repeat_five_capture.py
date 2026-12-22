import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import gamma, poisson

from scripts.repeat_five_capture import (
    METHODS, augment_zeros, corrections, features, fit, fits, posterior)


def test_integrated_likelihood_and_posterior_match_direct_quadrature():
    x = np.array([[0,1,3,0,1],[9,0,0,1,1]],float)
    rates = np.array([[.4,.8,2.,.6,1.],[2.5,1.3,1.,.1,.7]])
    mix = np.array([[.4,.6],[.7,.3]])
    probs,mean,logp = posterior(x,rates,mix)
    for i,counts in enumerate(x):
        weights = []
        for j,rate in enumerate(rates):
            def density(u):
                return gamma.pdf(u,4,scale=.25)*poisson.pmf(counts,u*rate).prod()
            p = quad(density,0,np.inf,epsabs=1.e-14)[0]
            m = quad(lambda u:u*density(u),0,np.inf,epsabs=1.e-14)[0]
            assert abs(mean[i,j]-m/p)<1.e-9
            weights.append(p*mix[i,j])
        np.testing.assert_allclose(probs[i],weights/np.sum(weights),rtol=1.e-9)
        assert abs(np.log(sum(weights))-logp[i])<1.e-9


def test_missing_empty_cells_and_fixed_scale_control():
    rates = np.array([[.2]*5,[.3]*5])
    mix = np.array([[.3,.7],[.6,.4]])
    sizes = np.array([4,7])
    for fixed in (False,True):
        missing = augment_zeros(sizes,rates,mix,fixed)
        zero = np.exp(-rates.sum(1)) if fixed else (4/(4+rates.sum(1)))**4
        np.testing.assert_allclose(missing,(missing.sum(1)+sizes)[:,None]*mix*zero)
    counts = np.array([[0,1,3,0,1],[9,0,0,1,1]])
    prob,mean,logp = posterior(counts,rates,mix,True)
    p = poisson.pmf(counts[:,None,:],rates).prod(2)*mix
    np.testing.assert_allclose(np.exp(logp),p.sum(1))
    np.testing.assert_allclose(prob,p/p.sum(1,keepdims=True))
    np.testing.assert_array_equal(mean,np.ones((2,2)))


def test_fits_equivariant_to_people_and_row_order_and_valid_on_constant_counts():
    rng = np.random.default_rng(413)
    x = [rng.integers(0,20,size=(k,5)) for k in (141,180,185)]
    first,info = fit(x,steps=4)
    other,_ = fit([p[::-1] for p in x[::-1]],steps=4)
    assert np.isfinite(info['log_likelihood']) and 0<info['missing_fraction']<1
    for p,r,sample in zip(first,other[::-1],x,strict=True):
        assert p.shape==(len(sample),84)
        np.testing.assert_allclose(p[:,:12].sum(1),1.,atol=1.e-12)
        np.testing.assert_allclose(p,r[::-1],atol=1.e-11,rtol=0.)
    v,_ = fit([np.full((12,5),.0)+1.],steps=3)
    assert np.isfinite(v[0]).all()
    assert np.isfinite(features(np.ones((5,5)),np.ones((12,5)),np.full((5,12),1/12))).all()
    with pytest.raises(ValueError):
        fit([np.zeros((12,5))])
    with pytest.raises(ValueError):
        fit([np.full((12,5),1.2)])


def test_measured_error_predictions_match_direct_regression():
    rng = np.random.default_rng(55)
    z = [rng.normal(size=(k,4)) for k in [154,188]]
    target = rng.normal(size=(2,128,6))
    changes = list(corrections(z,target))
    reference = np.stack([v[:128] for v in z]).reshape(2,4,32,4)
    reference -= reference.mean(2,keepdims=True)
    reference = reference.reshape(2,128,4)
    scale = np.maximum(.1,np.sqrt((reference**2).mean((0,1))))
    reference = (reference/scale).clip(-5,5).reshape(2,4,32,4)
    reference -= reference.mean(2,keepdims=True)
    query = z[0][128:]
    query = ((query-query.mean(0))/scale).clip(-5,5)
    query -= query.mean(0)
    for j,(n,reg) in enumerate([(2,.1),(1,1.)]):
        x = reference[:n].reshape(-1,4)
        w = np.linalg.lstsq(np.vstack([x,np.sqrt(len(x)*reg)*np.eye(4)]),
                            np.vstack([target[:n].reshape(-1,6),np.zeros((4,6))]),rcond=None)[0]
        np.testing.assert_allclose(changes[0][:,:,j],query@w,atol=1.e-13)


def test_held_site_cannot_affect_parameter_masks():
    rng = np.random.default_rng(72)
    x = rng.normal(size=(4,159,102))
    grams = dict(zip('abcd',x.transpose(0,2,1)@x,strict=True))
    weights = fits(grams,'d')
    grams['d'][:] = np.nan
    again = fits(grams,'d')
    assert tuple(weights)==METHODS and len(weights)==7
    for (name,w),ids in zip(weights.items(),([91,92],[93,94],[95,96],[97,98],[99,100],[89],[89,90]),strict=True):
        np.testing.assert_array_equal(w,again[name])
        np.testing.assert_array_equal(np.flatnonzero(w),np.r_[np.arange(89),ids])
