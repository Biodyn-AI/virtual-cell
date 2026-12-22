import numpy as np
from repeat_morphology_mass_denoise import latent


def test_last_corrupt_frame_identified_and_clean_slope_unchanged():
    t = np.tile(np.arange(5) / 2, (2, 1))
    v = 1 + 2 * t
    v[1, -1] += 1
    slope, adjustment = latent(t, v)
    np.testing.assert_allclose(slope, [2, 2])
    np.testing.assert_allclose(adjustment, [0, -1])
