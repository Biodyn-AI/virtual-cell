import numpy as np
from repeat_drug_aml_response_subgroups import shape_partition


def test_uses_only_the_two_neighbors_and_assigns_each_curve_once():
    z = np.array([[80, 0.75, 0.50, -8], [0, 0.5, 0.61, 7], [-200, 0.3, 0.2, 300]])
    masks = shape_partition(z)
    np.testing.assert_equal(masks["steep_decrease"], [True, False, False])
    np.testing.assert_equal(masks["reversal"], [False, True, False])
    np.testing.assert_equal(np.sum(list(masks.values()), axis=0), [1, 1, 1])
