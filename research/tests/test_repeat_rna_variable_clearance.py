import numpy as np
from repeat_rna_three_clock import posterior_forecast
from repeat_rna_variable_clearance import predict


def test_point_prior_matches_previous_posterior_including_missing_middle():
    c = np.array([[[8,15],[3,12],[4,12]], [[6,13],[0,0],[1,8]]])
    rate = np.array([.22,.55])
    expected = posterior_forecast(c,rate,1.,1.2,.7,.75,160)
    actual = predict(c,rate,1.,1.2,.7,0.,quadrature=5)
    for k in expected:
        np.testing.assert_allclose(actual[k],expected[k],atol=2e-15)


def test_one_gene_posterior_uses_joint_likelihood_of_clearance_and_mature_rate():
    from scipy.special import betaincinv
    from repeat_rna_binomial_decay import RATES
    from repeat_rna_washout_history import retention
    counts = np.array([[[3,5],[2,5],[2,5]]])
    half = .6
    logs, weights = np.polynomial.hermite.hermgauss(3)
    predicted = []
    posterior = []
    for z, weight in zip(logs, weights):
        h = half*np.exp(np.sqrt(2.)*.7*z)
        for amp in betaincinv(3.5,2.5,(np.arange(3)+.5)/3):
            p1, p2, p4 = (amp*retention(t,RATES,h) for t in (1,2,4))
            likelihood = p1**2*(1-p1)**3*p2**2*(1-p2)**3
            prior = np.exp(-.5*(np.log(RATES/.25)/.75)**2)
            predicted.extend(p4)
            posterior.extend(likelihood*prior*weight)
    expected = np.average(predicted,weights=posterior)
    got = predict(counts,np.array([.25]),1.,1.,half,.7,quadrature=3,nodes=3)
    np.testing.assert_allclose(got['mean'],expected,rtol=1e-13)


def test_continuous_median_interpolates_mass_between_clearance_grid_points():
    from repeat_rna_variable_clearance import continuous_median
    # Density 2z on z in [0,1] produces a median sqrt(1/2), far from either endpoint.
    assert abs(continuous_median(np.array([[0.,1.]]),np.array([[0.,2.]]))-np.sqrt(.5))<2e-8
    # Constant mass concentrated at a repeated response must also have a defined median.
    assert abs(continuous_median(np.array([[.15,.15,.15]]),np.ones((1,3)))-.15)<1e-10


def test_continuous_median_rejects_nonfinite_or_descending_response():
    import pytest
    from repeat_rna_variable_clearance import continuous_median
    for curve in ([0.,np.inf], [.4,.2], [0.,np.nan]):
        with pytest.raises(ValueError):
            continuous_median(np.array([curve]),np.ones((1,2)))
