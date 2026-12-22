import numpy as np
from scipy.integrate import quad

from repeat_rna_binomial_decay import conditional_grid, predictions


def test_likelihood_and_conditional_mean_match_independent_integration():
    a, n, b, m = 10, 31, 5, 28
    f = np.array([0.3, 0.65, 0.9])
    loglike, q, weight = conditional_grid(a, n, b, m, f)
    def density(level, retain):
        return level ** (a + b + .5) * (1-level) ** (n-a+.5) * (1-retain*level) ** (m-b) * retain**b
    actual = np.array([quad(density, 0, 1, args=(r,), epsabs=1e-40)[0] for r in f])
    np.testing.assert_allclose(loglike - loglike[0], np.log(actual / actual[0]), atol=2e-6)
    mean = np.array([quad(lambda x: x*density(x,r), 0, 1, epsabs=1e-40)[0]/v for r,v in zip(f,actual)])
    np.testing.assert_allclose((q*weight).sum(1), mean, atol=1e-6)


def test_large_counts_recover_latent_fraction_and_zero_signal_is_finite():
    c=np.array([[80000,100000,40000,100000],[0,20,0,20],[20,20,20,20]])
    refs=np.array([0.,-1.,1.]);absolute=np.array([.35,.2,.4])
    result=predictions(c,refs,absolute)
    assert abs(result['early/width0.75/power0.5/median'][0]-.2)<.01
    assert all(np.isfinite(v).all() and (v>=0).all() and (v<=1).all() for v in result.values())
