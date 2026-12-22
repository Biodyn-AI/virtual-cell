import numpy as np
from repeat_rna_splicing_uncertainty import (
    conditional_normal,
    mixture_median,
    measured_state,
    fold,
)


def test_conditional_reduces_to_gaussian_update_and_ignores_noisy_counts():
    observations = np.array([[1.0], [1.0]])
    noise = np.array([[0.0], [99.0]])
    logp, mean, cov = conditional_normal(
        observations, noise, np.zeros(2), np.array([[1.0, 0.75], [0.75, 2.0]])
    )
    np.testing.assert_allclose(mean[:, 1], [0.75, 0.0075])
    np.testing.assert_allclose(cov[:, 1, 1], [2 - 0.75**2, 2 - 0.75**2 / 100])
    assert np.isfinite(logp).all()


def test_masking_precursor_preserves_mature_counts_and_median_of_identical_components():
    counts = np.array([[0, 40, 0, 0, 4, 36, 0, 0]])
    z, v = measured_state(counts, False)
    zz, vv = measured_state(counts, True)
    np.testing.assert_array_equal(z[:, :2], zz[:, :2])
    assert zz.shape[1] > z.shape[1] and np.max(vv) > 1000
    m = np.array([[2.0, 2.0], [-1.0, -1.0]])
    np.testing.assert_allclose(
        mixture_median(np.ones_like(m) * 0.5, m, np.ones_like(m)), [2, -1], atol=1e-8
    )
    assert fold("ENSG00000000003") == fold("ENSG00000000003")
