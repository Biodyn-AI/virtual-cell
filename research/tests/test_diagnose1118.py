import numpy as np
from scripts.diagnose1118 import error_terms


def test_error_terms_distinguish_amplitude_and_direction():
    observed = np.array([1., -2., 3., np.nan])
    aligned = error_terms(observed, 2 * observed)
    assert aligned['optimal_scale'] == .5
    assert abs(aligned['scaled_mse']) < 1e-12
    assert abs(aligned['mse'] - 14/3) < 1e-12
    wrong = error_terms(observed, -observed)
    assert wrong['optimal_scale'] == 0.
    assert abs(wrong['scaled_mse'] - 14/3) < 1e-12
