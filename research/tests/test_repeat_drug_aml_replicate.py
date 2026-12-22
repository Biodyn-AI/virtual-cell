import numpy as np
from repeat_drug_aml_replicate import repeated_reference


def test_precommitted_replicate_is_excluded_from_evaluation_reference():
    # Repeated entries for technical replicate 1 form one value; final median uses 2 and 3.
    a, b = repeated_reference([3, 1, 1, 2], ["80", "200", "180", "50"])
    np.testing.assert_allclose([a, b], [1.9, 0.65])
    assert repeated_reference([2, 2], [20, 30]) is None
