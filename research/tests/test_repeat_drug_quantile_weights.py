import numpy as np
from repeat_drug_quantile_weights import fit_quantile_weights, apply_quantile_weights


def test_identical_experts_recover_equal_weights_and_identical_quantiles():
    rng = np.random.default_rng(42)
    raw = np.sort(rng.normal(size=(80,5)),axis=1)
    experts = np.repeat(raw[:,None,:],3,axis=1)
    weights = fit_quantile_weights(experts, rng.normal(size=80), np.ones(80), adjacent=.05)
    np.testing.assert_allclose(weights, np.ones((5,3))/3,atol=1e-8)
    forecasts, crossing = apply_quantile_weights(experts,weights)
    np.testing.assert_allclose(forecasts,raw)
    assert not crossing.any()


def test_separate_weights_recover_wider_tails_from_different_experts():
    y = np.linspace(-1,1,1001)
    left = [-.9,-.5,0,.1,.2]
    right = [-.2,-.1,0,.5,.9]
    x = np.broadcast_to(np.array([left,right]),(len(y),2,5))
    weights = fit_quantile_weights(x,y,np.ones(len(y)),adjacent=0.)
    assert weights[0,0] > weights[0,1] and weights[-1,1] > weights[-1,0]
    full, _ = apply_quantile_weights(x,weights)
    tied, _ = apply_quantile_weights(x,np.ones((5,2))*.5)
    assert abs(full[0,0]+.9) < abs(tied[0,0]+.9)


def test_sorting_repairs_crossings_and_reports_rows():
    x = np.array([[[0.,1.,2.,3.,4.],[5.,6.,7.,8.,9.]]])
    weights = np.array([[0,1],[1,0],[1,0],[1,0],[0,1]],float)
    forecasts,crossings=apply_quantile_weights(x,weights)
    np.testing.assert_allclose(forecasts,[[1.,2.,3.,5.,9.]])
    assert crossings.tolist()==[True]
