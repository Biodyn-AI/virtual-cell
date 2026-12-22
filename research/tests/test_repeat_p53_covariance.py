import numpy as np
from repeat_p53_covariance import conditional, forecast, kernel


def test_constant_level_matches_augmented_system_and_restricted_likelihood():
    observations = np.array([[1., 3., 1.5, 0.2, 1.3, 2.8]])
    covariance, future = kernel(6, 7, 8, .8, .12)
    estimate, evidence = conditional(observations, covariance, future)
    system = np.block([[covariance, np.ones((6, 1))], [np.ones((1, 6)), np.zeros((1, 1))]])
    weights = np.linalg.solve(system, np.r_[future, 1.])[:-1]
    assert np.allclose(estimate, observations @ weights)
    precision = np.linalg.inv(covariance)
    mean = (observations @ precision @ np.ones(6)) / precision.sum()
    residual = observations[0] - mean
    restricted = -.5 * (5*np.log(residual @ precision @ residual/5) + np.linalg.slogdet(covariance)[1] + np.log(precision.sum()))
    assert np.allclose(evidence, restricted)


def test_constant_traces_and_observation_units():
    rng = np.random.default_rng(42)
    profiles = rng.normal(size=(5, 19))
    profiles[0] = 4.
    groups = np.array(['one', 'one', 'two', 'two', 'two'])
    raw = forecast(profiles, groups)
    changed = forecast(7*profiles + 13, groups)
    assert len(raw) == 9
    for name in raw:
        assert np.allclose(changed[name], 7*raw[name] + 13)
        assert np.isclose(raw[name][0], 4)
