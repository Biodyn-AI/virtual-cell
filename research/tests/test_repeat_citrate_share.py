import numpy as np
import pytest
from scipy.optimize import approx_fprime
from scipy.special import expit

from scripts.repeat_citrate_condensation import predict_citrate
from scripts.repeat_citrate_share import _loss, design, endpoints, estimate


FIT = dict(oxaloacetate_share=.45, malate_shape=[.2, .5, .2, .1],
           median_labeled_malate=.16)


def samples():
    rng = np.random.default_rng(16)
    donors = np.repeat(np.arange(12), [2, 1, 3] * 4)
    n = len(donors)
    x = np.column_stack([rng.dirichlet([18, 1, 2, 4], n),
                         rng.dirichlet([15, 2, 3, 1, 1], n),
                         rng.uniform(.45, .92, n)])
    return x, donors, donors < 2


def mix(pair, share):
    return pair[:, 0] + share[:, None] * (pair[:, 1] - pair[:, 0])


def test_input_ratios_and_exact_interpolation_of_frozen_model():
    x, _, _ = samples()
    x[0, :4] = [1., 0., 0., 0.]
    x[1, 4:9] = [1., 0., 0., 0., 0.]
    x[2:4, -1] = [0., 1.]
    before = x.copy()
    z = design(x)
    single = 2 * (x[:, 1] + x[:, 2]) / 3
    double = x[:, 3] + x[:, 2] / 3
    np.testing.assert_allclose(z[:, 0], np.log((single + .0001)/(double + .0001)))
    np.testing.assert_allclose(z[:, 1], np.log((x[:, 5] + .0001)/(x[:, 6] + .0001)))
    np.testing.assert_allclose(z[:, 2], x[:, 4] - x[:, 9])
    pair = endpoints(FIT, x)
    assert pair.shape == (len(x), 2, 7) and pair.min() >= 0
    np.testing.assert_array_equal(pair[:, :, 0], x[:, [9, 9]])
    np.testing.assert_allclose(pair.sum(2), 1., atol=1e-14, rtol=0.)
    for scale in (0., .5, 1.):
        share = np.divide(scale * single, single + double, out=np.zeros(len(x)),
                          where=single + double > 0)
        frozen = predict_citrate(FIT, x, shape_prior=2., share_prior=.75,
                                 acetyl_from_lactate=scale)
        np.testing.assert_allclose(mix(pair, share), frozen, atol=1e-15, rtol=0.)
    np.testing.assert_array_equal(x, before)


def test_objective_gradient_and_penalty_match_absolute_fraction_loss():
    x, _, _ = samples()
    pair = endpoints(FIT, x)
    z = np.column_stack([np.ones(len(x)), design(x)])
    y = mix(pair, np.linspace(.05, .95, len(x)))
    weight = np.arange(1., len(x)+1)
    weight /= weight.sum()
    theta = np.array([-.31, .45, -.25, .6])
    penalty = .01

    def direct(t):
        diff = mix(pair, expit(z @ t)) - y
        return .5 * weight @ np.sqrt(diff**2 + 1e-10).sum(1) + penalty * (t[1:]**2).sum()

    value, grad = _loss(theta, z, pair[:, 0] - y, pair[:, 1] - pair[:, 0], weight, penalty)
    assert value == pytest.approx(direct(theta), abs=1e-14)
    np.testing.assert_allclose(grad, approx_fprime(theta, direct, 1e-7), atol=1e-8, rtol=1e-5)


@pytest.mark.parametrize("mode", ["full", "lactate", "constant"])
def test_no_held_leakage_and_duplicating_whole_training_donor(mode):
    x, donors, held = samples()
    z = design(x)
    pair = endpoints(FIT, x)
    y = mix(pair, expit(z @ [1., -.35, 2.]))
    pred, share = estimate(z, pair, y, donors, held, .001, mode=mode)
    assert pred.shape == (held.sum(), 7) and share.shape == (held.sum(),)
    assert np.all((0 <= share) & (share <= 1))
    np.testing.assert_array_equal(pred[:, 0], x[held, 9])
    np.testing.assert_allclose(pred.sum(1), 1.)
    y[held] = np.nan
    if mode != "full":
        z[:, 1:] = 0
    unchanged = estimate(z, pair, y, donors, held, .001, mode=mode)
    np.testing.assert_array_equal(unchanged[1], share)
    indices = np.r_[np.arange(len(x)), np.flatnonzero(donors == 2)]
    repeated = estimate(z[indices], pair[indices], y[indices], donors[indices],
                        held[indices], .001, mode=mode)
    np.testing.assert_allclose(repeated[1], share, atol=1e-7, rtol=0)


def test_constant_fit_and_recovery_of_varying_share():
    x, donors, held = samples()
    z, pair = design(x), endpoints(FIT, x)
    y = mix(pair, np.full(len(x), .84))
    _, share = estimate(z, pair, y, donors, held, .1, mode="constant")
    np.testing.assert_allclose(share, .84, rtol=0., atol=1e-7)
    true = expit(.35 + z @ [.5, -.8, 1.2])
    _, share = estimate(z, pair, mix(pair, true), donors, held, 1e-5)
    np.testing.assert_allclose(share, true[held], rtol=0., atol=1e-5)


def test_reject_partial_donor_and_all_held_folds():
    x, donors, held = samples()
    z, pair = design(x), endpoints(FIT, x)
    held[0] = False
    for mask in (held, np.ones(len(x), dtype=bool)):
        with pytest.raises(ValueError):
            estimate(z, pair, pair[:, 0], donors, mask, .001)
