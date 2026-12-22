import numpy as np
from repeat_drug_plate_precision import (
    precision_weights,
    weighted_median,
    variance_projections,
)
from repeat_drug_control_growth import historical_projections


def test_missing_single_plate_fallback_is_exact_original():
    y = np.array([-5.0, 75.0, 103.0])
    z = np.array([0.1, 0.2, 0.11])
    c = np.array([0.3, 0.7, 0.25])
    n = np.ones(3, int)
    v = np.full(3, np.nan)
    w = precision_weights(z, n, v)
    np.testing.assert_array_equal(w, np.ones(3))
    original = historical_projections(y, z, c, 0.45)
    out = variance_projections(y, z, c, 0.45, n, v, v)
    assert out["plate_weighted_rate"] == original["regularized_rate"]
    assert out["plate_weighted_median"] == np.median(y)


def test_noisy_date_has_bounded_lower_influence():
    n = np.array([6, 6, 6])
    v = np.array([1.0, 1.0, 1000.0])
    centers = np.array([0.0, 0.0, 0.0])
    w = precision_weights(centers, n, v)
    assert w[2] < w[0] and w[0] / w[2] <= 9 + 1e-12
    np.testing.assert_allclose(w.mean(), 1)
    np.testing.assert_allclose(weighted_median([0, 5, 8, 10], [1, 1, 1, 1]), 6.5)
