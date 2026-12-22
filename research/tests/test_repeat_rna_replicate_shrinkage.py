import numpy as np
import pytest
from repeat_rna_replicate_shrinkage import choose_strength


def test_reproducible_proportions_prefer_the_unshrunk_baseline():
    cov = np.tile([100, 200, 300], (4, 1))
    converted = (cov * np.array([.01, .05, .1, .2])[:, None]).astype(int)
    strength, losses = choose_strength(converted, cov)
    assert strength == 0 and losses[0] == pytest.approx(0, abs=1e-14)


def test_inconsistent_sparse_cultures_favor_population_mean():
    converted = np.array([[3, 0, 0], [0, 3, 0], [0, 0, 3], [3, 0, 0], [0, 3, 0], [0, 0, 3]])
    strength, losses = choose_strength(converted, np.full_like(converted, 10))
    assert strength > 0 and losses[strength] < losses[0]
    with pytest.raises(ValueError):
        choose_strength(converted, np.zeros_like(converted))


def test_units_with_no_coverage_are_excluded_from_withheld_measurement():
    covered = np.array([[0, 20, 20], [20, 0, 20], [20, 20, 0]])
    converted = covered // 10
    strength, scores = choose_strength(converted, covered)
    assert min(scores.values()) == pytest.approx(0., abs=1e-15)
