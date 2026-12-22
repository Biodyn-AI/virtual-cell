import numpy as np
from repeat_rna_identity_release import bounded_lower


def test_identical_forecasts_have_exact_zero_uncertainty():
    pred = np.array([[0.2, 0.2], [0.4, 0.4]])
    got = bounded_lower(np.array([0.3, 0.5]), pred, 0, np.array(["a", "b"]), 0.01)
    np.testing.assert_array_equal(got, [0.0, 0.0])


def test_same_mean_clustered_measurements_have_wider_lower_limit():
    pred = np.array([[0.5, 0.4]] * 4)
    truth = np.full(4, 0.5)
    gen = bounded_lower(truth, pred, 0, np.arange(4), 0.01)
    chromosome = bounded_lower(truth, pred, 0, np.zeros(4), 0.01)
    assert gen[1] > chromosome[1]
    np.testing.assert_allclose(gen[1], 0.1 - 0.1 * np.sqrt(2 * np.log(100) / 4))
