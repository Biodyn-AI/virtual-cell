"""Independent checks for reported tails and adaptation using no middle outcomes."""
import numpy as np
from scipy.stats import t
from scripts.repeat_diagonal_limits import limits, likelihood, forecast, bank
from scripts.repeat_diagonal_response import templates, bayes


def test_reporting_bounds_by_screen():
    x = np.full((25, 4), 95.)
    assert limits(x) == (False, False)
    x[0, :2] = [0., 100.]
    assert limits(x) == (True, True)
    x[-1, -1] = 100.1
    assert limits(x) == (True, False)
    x[-1, 0] = -.01
    assert limits(x) == (False, False)


def test_likelihood_at_reporting_boundaries():
    curves = templates(4).reshape(-1,5)
    scale = np.tile([5., 10., 20.], 16)
    row = np.array([100., 100., 51., 0.])
    density = t.pdf(row, df=4, loc=curves[:, [0,1,3,4]], scale=scale[:,None])
    for lower, upper in [(True, False), (False, True), (True, True), (False, False)]:
        expected = density.copy()
        if upper:
            expected[:, :2] = t.sf(100., df=4, loc=curves[:,:2], scale=scale[:,None])
        if lower:
            expected[:, -1] = t.cdf(0., df=4, loc=curves[:,-1], scale=scale)
        np.testing.assert_allclose(likelihood(row, curves, scale, (lower,upper)),
                                   expected.prod(1), atol=1e-21, rtol=2e-10)


def test_original_bank_agrees_and_new_quartiles_are_equal():
    curves = templates(7)
    np.testing.assert_array_equal(bank(7, False), curves)
    top = bank(7, True)[2,:,0]
    assert np.sum(top<100)==64
    assert all(max(v)<=min(w) for v,w in zip(np.split(top,4),np.split(top,4)[1:]))


def test_row_exchange_and_no_false_limits():
    x = np.array([[104., 99., 100., 57.], [88., 44., 40., 33.], [109., 99., 54., 1.]])
    previous = bayes(x, power=6)[0]['diagonal_response']
    got, weights = forecast(x,previous,power=6)
    assert len(got)==6 and 'diagonal_limits' in got
    np.testing.assert_allclose(got['limits_only'], previous, atol=1e-8, rtol=0.)
    np.testing.assert_allclose(got['diagonal_limits'], got['wide_only'], atol=1e-8, rtol=0.)
    reverse, w = forecast(x[::-1],previous[::-1],power=6)
    for k in got:
        np.testing.assert_allclose(got[k],reverse[k][::-1],atol=1.e-8)
    for k in weights:
        np.testing.assert_allclose(weights[k],w[k],atol=1.e-12)
    bounded = np.clip(x,0.,100.)
    bounded[2,-1]=0.
    adjusted = forecast(bounded, previous, power=6)[0]['diagonal_limits']
    assert np.all((0 <= adjusted)&(adjusted <= 100))
