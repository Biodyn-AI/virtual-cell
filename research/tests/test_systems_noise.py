"""Synthetic Gaussian and count references for the cross-laboratory estimator."""
import numpy as np
from scipy.special import ndtr
import pytest

from vhcell import systems_noise as m


def test_gamma_poisson_exposure_and_baseline_orientation():
    # Identical normalized repeats give zero empirical excess. Four prior groups
    # at 0.0025 keep the small regularizer in all three count groups.
    sizes=np.array([[1.,2.,4.]]*3)
    counts=np.array([[[30.],[120.],[20.]]])*sizes
    variance=m.technical_variance(counts,sizes)
    expected=(np.mean(1./sizes,axis=1)/np.array([30.,120.,20.])+.0025*4/7)/(3*np.log(2)**2)
    np.testing.assert_allclose(variance[0],expected)
    error=m.assay_noise(np.array([10.,30.]),np.zeros((1,2)),variance)
    np.testing.assert_allclose(error[0],np.diag(expected[1:]+.035**2)+expected[0]+.5*.035**2)
    assert m.technical_variance(counts*10,sizes).max()<variance.max()
    with pytest.raises(ValueError):
        m.technical_variance(counts,-sizes)


def test_sampling_variance_matches_simulated_poisson_draws():
    rng=np.random.default_rng(604)
    x=rng.poisson(25,size=(5000,3,3))
    observed=np.log2(x.mean(axis=2)).var(axis=0)
    # Empirical excess dispersion is never negative and hence slightly conservative.
    expected=np.median(m.technical_variance(x,np.ones((3,3))),axis=0)
    np.testing.assert_allclose(expected,observed,rtol=.20)


def test_conditional_gaussian_matches_full_block_and_zero_sharing():
    y=np.array([[.3,-.4,.7]])
    same=np.equal.outer([0,0,1],[0,0,1])
    prior=np.array([[[1.,.25,.25],[.25,1.,1.],[.25,1.,1.]]])
    observation=np.array([[[.4,.1,0],[.1,.2,0],[0,0,.4]]])
    logp,mu,var=m.component(y,prior,observation,same,.75,.35,.17)
    cov=.75**2*prior[0]
    shared=.35*cov
    total=shared+(cov-shared)*same+observation[0]
    gain=shared@np.linalg.pinv(total)
    np.testing.assert_allclose(mu[0],gain@y[0])
    np.testing.assert_allclose(var[0],np.diag(cov-gain@shared)+.17)
    np.testing.assert_allclose(logp[0],-.5*(np.log(np.linalg.det(total))+y[0]@np.linalg.pinv(total)@y[0]))
    _,zero,_=m.component(y,prior,observation,same,.75,0.,.17)
    np.testing.assert_array_equal(zero,0.)


def test_agreement_changes_likelihood_of_shared_effect():
    y=np.array([[.7,.7],[.7,-.7]])
    prior=np.ones((2,2,2))
    error=np.tile(.01*np.eye(2),(2,1,1))
    independent=m.component(y,prior,error,np.eye(2),.75,0.,.1)[0]
    shared=m.component(y,prior,error,np.eye(2),.75,.95,.1)[0]
    assert shared[0]>independent[0] and shared[1]<independent[1]


def test_mixture_median_inverts_cdf_and_em_is_normalized():
    weights=m.responsibilities(np.array([[0.,2.],[1.,1.],[1.,1.]]))
    np.testing.assert_allclose(weights.sum(axis=1),1.)
    means=np.tile(np.array([[[-1.,2.],[0.,.1]]]),(3,1,1))
    variances=np.ones_like(means)*.25
    estimate=m.mixture_median(weights,means,variances)
    cdf=np.sum(weights[:,None,:]*ndtr((estimate[:,:,None]-means)/.5),axis=2)
    np.testing.assert_allclose(cdf,.5,atol=2e-11)


def test_interpolate_after_alignment_and_hold_last_finite():
    y=np.array([[1.,np.nan,2.,4.],[np.nan,np.nan,np.nan,np.nan]])
    predicted=m.interpolate(y,np.array([20.,50.,20.,30.]),[0.,10.,20.,25.,60.])
    np.testing.assert_allclose(predicted,[[0.,.75,1.5,2.75,4.],[0.,0.,0.,0.,0.]])


def test_full_roster_two_training_assays_and_no_signal():
    genes=np.array([f'SYN{i}' for i in range(10)])
    first=np.array([[0.,0.,0.]]+[[.05*i,.1*i,.05*i] for i in range(1,10)])
    first[0]=np.nan
    second=first*.9
    training=[(genes,np.array([30,60,120]),first),(genes,np.array([20,60,120]),second)]
    output=m.forecasts(training,genes,[0.,15.,150.,200.],np.full(10,200.),np.zeros((10,6)))
    assert tuple(output)==m.NAMES and m.NAMES[-1]=='noise_eb'
    for k,item in output.items():
        assert item.shape==(10,4) and np.isfinite(item).all(),k
        np.testing.assert_array_equal(item[0],0.)
        np.testing.assert_array_equal(item[:,0],0.)
        np.testing.assert_allclose(item[:,2],item[:,3])
    with pytest.raises(ValueError):
        m.forecasts(training,genes,[15.],np.full(10,200.),np.zeros((10,6)),
                    technical=np.full((10,4),.02))


def test_source_count_covariance_changes_posterior_without_reordering():
    genes=np.array([f'G{i}' for i in range(20)])
    assay=np.zeros((20,4))
    assay[:2]=np.array([.5,.9,1.,.9])
    variance=np.full((20,5),.004)
    variance[1]=.9
    output=m.forecasts([(genes,np.array([15,40,90,180]),assay)],genes,[60.,90.],
                       np.full(20,300.),np.zeros((20,4)),technical=variance)
    assert output['noise_eb'][0,1]>output['noise_eb'][1,1]
    np.testing.assert_allclose(output['noise_uniform'][0],output['noise_uniform'][1])
