import numpy as np
from repeat_rna_zero_calibration import latent_extrapolation, rank_features


def test_latent_projection_preserves_accurate_high_count_exponential_decay():
    rng = np.random.default_rng(42)
    n = 4096
    s0 = rng.uniform(0.25, 0.85, 120)
    s2 = s0 * rng.uniform(0.55, 0.95, 120)
    c = np.zeros((120, 8), int)
    c[:, 0] = np.rint(n * s0)
    c[:, 1] = n - c[:, 0]
    c[:, 4] = np.rint(n * s2)
    c[:, 5] = n - c[:, 4]
    out = latent_extrapolation(c, 1, True)
    np.testing.assert_allclose(np.mean(abs(out - s2**2 / s0)), 0, atol=0.002)


def test_target_ranks_and_training_ranks_respect_physical_ties():
    x = np.array([[4.0, 7.0], [5.0, 7.0], [5.0, 7.0], [8.0, 7.0]])
    ranks = rank_features(x, x)
    assert np.all(ranks[:, 1] == 0.5)
    np.testing.assert_array_equal(ranks[:, 0], [0.125, 0.5, 0.5, 0.875])
