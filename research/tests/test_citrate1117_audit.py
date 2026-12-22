import numpy as np
import pytest
from scripts import citrate1117 as trial
from scripts import citrate1117_audit as check
from scripts import citrate1117_predict as endpoint


def test_exact_blend_matches_exhaustive_search():
    rng = np.random.default_rng(42)
    a, b, y = rng.normal(size=(3, 5, 6))
    weight = np.array([.6,.1,.1,.1,.1])
    mix = check.optimal(a, b, y, weight)
    def loss(f):
        return weight @ abs(f * a + (1 - f) * b - y).sum(1)
    brute = min(loss(i) for i in np.linspace(0, 1, 2001))
    assert 0. <= mix <= 1. and loss(mix) <= brute + 1.e-12
    assert check.optimal(a, a, y, weight) == 0.
    assert check.optimal(a, b, a, weight) == pytest.approx(1.)


def test_quadratic_replay_across_instrument_regimes():
    rng = np.random.default_rng(1117)
    inputs = np.c_[rng.dirichlet(np.ones(4), 35), rng.dirichlet(np.ones(5), 35),
                   np.linspace(.001, .999, 35)]
    for instrument in [True, False]:
        y, active = trial.mechanism(inputs, 1.2, instrument)
        alternate = np.array([check.independent(x, 1.2, instrument) for x in inputs])
        np.testing.assert_allclose(y, alternate, atol=1e-10)
        assert bool(active.any()) == instrument


def test_deployable_endpoint_checks_inputs():
    point = [.5, .2, .2, .1, .6, .1, .1, .1, .1, .3]
    assert sum(endpoint.predict(point, False)) == pytest.approx(.3)
    for invalid in [point[:-1], [1.] + point[1:], point[:-1] + [1.01], point + [1.],
                    point[:-1] + [np.nan], [1., 0., 0., 0.] + point[4:]]:
        with pytest.raises(ValueError):
            endpoint.predict(invalid, False)


def test_held_program_does_not_change_fitted_rival():
    bank = {"new": np.zeros((3, 1)), "hybrid1084": np.ones((3, 1)), "B": np.zeros((3, 1))}
    y = np.array([[.09], [.30], [.85]])
    altered = y.copy()
    altered[-1] = 0.
    weights = np.array([.25, .75, 0.])
    a, b = [check.evaluate(bank, z, weights) for z in [y, altered]]
    assert a["continuous_pair"] == b["continuous_pair"]
    np.testing.assert_allclose(check.chosen(bank, a), .30)
