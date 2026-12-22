import numpy as np
from repeat_label_free_count_spectrum import inverse_count, spectrum


def test_local_frequency_distinguishes_a_regular_cell_scale_from_a_blank():
    grid = np.arange(128, dtype=float)
    a = np.full((128, 128), 100.0)
    b = a + np.sin(2 * np.pi * grid[None, :] / 12.0)
    blank, pattern = spectrum(a), spectrum(b)
    assert np.array_equal(blank[:10], np.zeros(10))
    assert np.argmax(pattern[:5]) == 2
    assert pattern[7] > 100 * max(pattern[5], pattern[9])


def test_noise_aware_inverse_resolves_a_known_additive_spectrum_and_survives_constant_calibration():
    y = np.arange(1.0, 13.0)
    x = y[:, None] * np.array([0.3, 1.0, 2.0, 0.8, 1.3]) + np.array(
        [1.2, 2.0, 4.0, 0.1, 0.4]
    )
    point = inverse_count(x, y, x[[1, 8]], prior=True, diagonal=False)
    np.testing.assert_allclose(point, [2.0, 9.0], atol=0.001)
    np.testing.assert_allclose(
        inverse_count(x, np.full(12, 5.0), x[:3], prior=True, diagonal=False), [5.0] * 3
    )
