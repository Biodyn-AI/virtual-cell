import numpy as np
from scripts import division1135 as model


def test_background_response_is_local_and_protects_large_scores():
    p = np.array([.01, .8, .03, .4])
    group = np.array([0, 0, 1, 1])
    rate = np.array([0., 0., 1., 1.])
    y = model.candidates(p, p, rate, group)['background']
    assert y[0] < p[0] and p[1]-y[1] < p[0]-y[0]
    np.testing.assert_allclose(y[2:], p[2:])
    np.testing.assert_allclose(y[:2], model.candidates(p[:2],p[:2],rate[:2],group[:2])['background'])


def test_tilt_saturates_and_handles_probability_limits():
    p = np.array([0., 1., .4, .4])
    q = np.array([.5, .5, .2, .8])
    answers = model.candidates(p, q, np.ones(4), np.zeros(4, int))
    assert answers['tilt'][2] > .4 > answers['tilt'][3]
    for v in answers.values():
        np.testing.assert_allclose(v[:2], p[:2])
        assert np.all((0 <= v) & (v <= 1))
