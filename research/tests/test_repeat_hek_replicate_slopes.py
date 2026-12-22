import itertools

import numpy as np

from repeat_hek_replicate_slopes import slope_moments


def test_covariances_match_enumeration_with_shared_and_separate_middle_cultures():
    rng = np.random.default_rng(600)
    cube = rng.normal(size=(30, 3, 3))
    corr = np.cov(cube.reshape(30, 9), rowvar=False)
    info = slope_moments(corr)
    cov = lambda x, y: np.cov(x, y)[0, 1]
    distinct, shared, reliable = [], [], []
    for a, b, c, d in itertools.product(range(3), repeat=4):
        x = cube[:, 1, b] - cube[:, 0, a]
        y = cube[:, 2, d] - cube[:, 1, c]
        (shared if b == c else distinct).append(cov(x, y))
        if a != d and b != c:
            reliable.append(cov(x, cube[:, 1, c] - cube[:, 0, d]))
    np.testing.assert_allclose(info["early_signal"], np.mean(reliable))
    np.testing.assert_allclose(info["shared_middle_covariance"], np.mean(shared))
    np.testing.assert_allclose(info["disjoint_middle_covariance"], np.mean(distinct))
    assert info["disjoint_middle_covariance"] > info["shared_middle_covariance"]


def test_perfectly_repeated_true_rates_have_unit_reliability():
    g = np.arange(20, dtype=float)
    cube = np.stack([np.repeat((g * s)[:, None], 3, axis=1) for s in (1, 0.8, 0.6)], axis=1)
    cov = np.cov(cube.reshape(20, 9), rowvar=False)
    table = slope_moments(np.stack([cov, cov]))
    for key in ("early_reliability", "late_reliability", "corrected_temporal_correlation"):
        np.testing.assert_allclose(table[key], [1, 1])
