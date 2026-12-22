import numpy as np
import pytest

from repeat_rna_fraction_intervals import empirical_quantiles, fraction_scale
from repeat_rna_local_intervals import predict_intervals, predict_locally_centered_intervals


def test_one_neighbor_uses_the_matching_gene_profile():
    counts = np.array([[[5, 50], [4, 50], [3, 50]], [[95, 100], [90, 100], [80, 100]]])
    center = np.array([.1, .6])
    observed = np.array([.2, .5])
    actual = predict_intervals(counts, center, observed, counts[::-1], center[::-1],
                               [.05, .5, .95], neighbors=1)
    np.testing.assert_allclose(actual, np.repeat(observed[::-1, None], 3, axis=1))


@pytest.mark.parametrize("signed", [True, False])
def test_all_neighbors_recover_the_historical_interval(signed):
    a = np.arange(6)
    counts = np.stack((a + 1, 10 * a + 15), axis=1)[:, None, :].repeat(3, axis=1)
    center = np.linspace(.05, .8, 6)
    observed = center + np.linspace(.1, -.2, 6)
    levels = [.11, .33, .50, .72, .87]
    scale = fraction_scale(center, counts[:, -1, 1], "capped")
    expected = empirical_quantiles(center, observed, scale, center, scale, levels, signed=signed)
    actual = predict_intervals(counts, center, observed, counts, center, levels, neighbors=6, signed=signed)
    np.testing.assert_allclose(actual, expected)


def test_invalid_pair_and_outcomes_are_rejected():
    counts = np.zeros((2, 3, 2), dtype=int)
    with pytest.raises(ValueError, match="fraction"):
        predict_intervals(counts, [.1, .2], [1.01, .5], counts, [.1, .2], [.5], neighbors=1)
    counts[0, 0] = [3, 2]
    with pytest.raises(ValueError, match="counts"):
        predict_intervals(counts, [.1, .2], [.5, .5], counts, [.1, .2], [.5], neighbors=1)


def test_local_center_preserves_bounded_global_quantile_offsets():
    counts = np.array([[[0, 10]] * 3, [[1, 21]] * 3, [[4, 17]] * 3])
    center = np.array([.02, .25, .48])
    observed = np.array([.15, .12, .18])
    levels = np.array([.05, .5, .95])
    scale = fraction_scale(center, counts[:, -1, 1], "capped")
    global_shape = empirical_quantiles(center, observed, scale, center, scale, levels)
    expected = np.clip(observed[:, None] + global_shape - center[:, None], 0, 1)
    actual = predict_locally_centered_intervals(counts, center, observed, counts, center,
                                               levels, neighbors=1)
    np.testing.assert_allclose(actual, expected)
