import numpy as np
from repeat_p53_nutlin_ode import calibrate


def test_affine_observation_link_and_flat_model():
    course = np.linspace(.3, 1.4, 20)
    early = np.stack([8+4*course[:-1], 13-course[:-1]])
    predictions, error = calibrate(early, course)
    assert np.isclose(predictions[0], 8+4*course[-1]) and error[0] < 1e-20
    assert np.isclose(predictions[1], early[1].mean())
    assert np.allclose(calibrate(early, np.ones(20))[0], early.mean(axis=1))
