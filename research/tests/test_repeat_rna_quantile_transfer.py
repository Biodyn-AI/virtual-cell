import numpy as np
import pytest

from repeat_rna_quantile_transfer import combine_quantiles, component_gains


def test_center_and_shape_can_come_from_different_models():
    predictions = np.array([[[1., 2., 4.], [4., 7., 8.]]])
    combined = combine_quantiles(predictions, [1., 0.], [0., 1.])
    np.testing.assert_array_equal(combined, [[-1., 2., 3.]])
    weights = [.25, .75]
    np.testing.assert_allclose(combine_quantiles(predictions, weights, weights),
                               np.average(predictions, axis=1, weights=weights))


def test_component_allocation_sums_to_the_full_per_gene_gain():
    center, shape = component_gains(np.array([10., 4.]), np.array([8., 2.]),
                                    np.array([6., 6.]), np.array([3., 1.]))
    np.testing.assert_allclose(center, [2.5, 3.5])
    np.testing.assert_allclose(center + shape, [7., 3.])


@pytest.mark.parametrize("weights", [[-.1, 1.1], [.4, .5], [1.], [np.nan, 0.]])
def test_invalid_weights_are_rejected(weights):
    with pytest.raises(ValueError):
        combine_quantiles(np.zeros((1, 2, 3)), weights, [.5, .5])
