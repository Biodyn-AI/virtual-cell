import itertools

import numpy as np
from repeat_label_free_count_exact_bootstrap import bootstrap, date_losses


def test_exact_weighted_allocations_match_full_ordered_draws_with_changing_rivals():
    groups = ["a", "a", "b", "c", "d"]
    y = [2, 3, 7, 5, 1]
    predictions = [[2, 5, 6, 6, 2], [4, 3, 3, 6, 0], [1, 1, 7, 7, 1]]
    losses, sizes = date_losses(predictions, y, groups, 0)
    actual = bootstrap(losses, sizes, 0.05)
    ordered = []
    for entries in itertools.product(range(4), repeat=4):
        idx = list(entries)
        ordered.append(losses[idx].sum(0).min() / sizes[idx].sum())
    assert actual["allocations"] == 35 and actual["ordered_resamples"] == 256
    assert actual["nonpositive_ordered"] == sum(v <= 0 for v in ordered)
    assert np.isclose(actual["lower"], np.quantile(ordered, 0.05, method="lower"))
    assert np.isclose(actual["q975"], np.quantile(ordered, 0.975, method="lower"))


def test_equal_competitor_prevents_a_positive_margin_and_sampling_bounds_are_reported():
    delta = np.zeros((13, 2))
    delta[:, 1] = 1.0
    output = bootstrap(delta, np.ones(13), 0.01, draws=5000, seed=5)
    assert output["lower"] == 0 and output["nonpositive_draws"] == 5000
    assert output["lower_quantile_mc95"] == [0.0, 0.0]
