import numpy as np
from repeat_label_free_count_tile_density import field_log_rate, local_features


def test_density_sum_recovers_uniform_and_heterogeneous_rates():
    beta = np.array([1.0])
    x = np.array([[[0.0], [0.0]], [[np.log(2)], [np.log(4)]]])
    assert np.allclose(field_log_rate(x, beta), [0, np.log(3)])
    assert np.allclose(field_log_rate(x[:, ::-1], beta), field_log_rate(x, beta))


def test_flat_image_retains_sixteen_equal_nonnegative_local_measurements():
    features = local_features(np.ones((128, 128)))
    assert features.shape[0] == 16
    assert np.all(features == 0)


def test_rate_and_direct_controls_fit_finite_calibrated_fields():
    from repeat_label_free_count_tile_density import numerical_bank

    rng = np.random.default_rng(42)
    x = rng.normal(size=(30, 16, 3))
    y = np.arange(30) + 2
    field = numerical_bank([(x[15:], y[15:])], x[:10], y[:10], x[10:15])
    assert len(field) == 21
    assert all(
        v.shape == (5,) and np.all(np.isfinite(v)) and np.all(v >= 0)
        for v in field.values()
    )
