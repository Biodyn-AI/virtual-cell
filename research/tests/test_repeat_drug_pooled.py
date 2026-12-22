import numpy as np
from repeat_drug_pooled import losses_by_family


def test_family_weight_does_not_depend_on_number_of_drug_curves():
    y = np.array([0.0, 0.0, 1.0])
    pred = np.array([[0.1, 0.3, 1.3], [0.03, 0.01, 1.7]])
    groups = np.array(["a", "a", "b"])
    got = losses_by_family(abs(pred - y), groups, ["a", "b"])
    np.testing.assert_allclose(got, [[0.2, 0.3], [0.02, 0.7]])
