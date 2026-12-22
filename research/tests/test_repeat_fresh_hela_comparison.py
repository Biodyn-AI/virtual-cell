import numpy as np
from repeat_fresh_hela_comparison import comparison_fields, distinct_opponents


def test_matched_comparison_separates_external_sequence_and_pooled_training():
    names = ["61/site/kumo_large/direct/median", "61/site/direct/extra_trees",
             "51/site/abs", "66/site/abs", "bric", "saluki", "median", "61/pooled/abs"]
    groups = comparison_fields(names)
    assert groups["equal_inputs_and_training"] == [0, 1, 4, 6]
    assert set(groups["all_available"]) == set(range(8))
    assert set(groups["same_or_narrower"]) == {0, 1, 2, 4, 6, 7}


def test_only_exact_prediction_aliases_are_removed():
    v = np.array([[.4, .4, .4, .3], [.2, .2, .20000000001, .5]])
    rivals, aliases = distinct_opponents(v, [0, 1, 2, 3], 0)
    assert rivals == [2, 3]
    assert aliases == [1]
