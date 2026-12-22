import numpy as np
from scipy.stats import binom
from repeat_rna_reproducibility import binomial_deviation, split_evidence


def test_count_sampling_deviation_matches_exact_enumeration():
    for n, p in ((1, 0.5), (4, 0.25), (9, 0.737), (50, 0.02)):
        k = np.arange(n + 1)
        np.testing.assert_allclose(
            binomial_deviation(n, p),
            np.sum(np.abs(k / n - p) * binom.pmf(k, n, p)),
            atol=1e-14,
        )


def test_disjoint_splits_skip_zero_denominators_and_preserve_endpoint_error():
    sl = np.array([[4, 4], [0, 2], [8, 2]])
    su = np.array([[4, 4], [0, 8], [2, 8]])
    v = split_evidence(sl, su, np.array([0.5, 0.2, 0.4]), [0], [1])
    assert v["matched_genes"] == 2
    np.testing.assert_allclose(v["split_mae"], 0.3)
    np.testing.assert_allclose(v["forecast_mae_full_matched"], 0.05)
