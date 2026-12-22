import numpy as np
from repeat_native_growth_history import denoised, estimate, features


def test_identical_exponential_growth_survives_count_noise_shrinkage():
    raw = np.array([[10, 20, 40], [20, 40, 80]], float) - 1
    x = features(raw, np.array(["a", "a"]), np.array(["x", "x"]))
    for tau in (0.03, 0.12, 0.48):
        assert np.allclose(denoised(x, tau), 1)
    assert np.allclose(estimate(x, np.ones(2), np.array(["a", "b"]), x, 0.12, 1), 1)
