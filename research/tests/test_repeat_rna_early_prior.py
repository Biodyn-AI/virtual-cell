import numpy as np
from repeat_rna_early_prior import estimate_prior, log_weights
from repeat_rna_binomial_decay import RATES


def test_normalized_prior_and_uniform_likelihood_cannot_identify_parameters():
    x = np.array([-.7, 0., .9])
    cov = np.array([0, 1, 2])
    theta = np.array([-1., .5, np.log(.7), np.log(.4), np.log(.3)])
    logp = log_weights(theta, x, cov, "coverage")
    np.testing.assert_allclose(np.exp(logp).sum(axis=1), 1)
    assert np.all(np.isfinite(logp))


def test_early_evidence_recovers_historical_rate_order_and_center():
    rng = np.random.default_rng(42)
    x = rng.normal(size=180)
    cov = np.tile([0, 1, 2], 60)
    rates = -.8 + .6*x + rng.normal(0,.15,size=len(x))
    logev = -.5*((np.log(RATES)[None,:]-rates[:,None])/.035)**2
    params, objective = estimate_prior(logev, x, cov, "coverage")
    assert np.isfinite(objective)
    assert abs(params[0] + .8) < .07 and abs(params[1]-.6)<.08
    fitted = np.exp(params[2:])
    assert (fitted>.1).all() and (fitted<.23).all()
