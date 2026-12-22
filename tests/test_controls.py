from itertools import permutations

import numpy as np
import pytest

from vhcell.paired import assignment, composition


def test_permutation_expectation_matches_exhaustive_enumeration():
    rng = np.random.default_rng(413)
    p, y = rng.normal(size=(2, 5, 6))
    direct = [
        np.mean((p[list(order)] - y) ** 2) for order in permutations(range(len(y)))
    ]
    assert assignment(p, y)["random"] == pytest.approx(np.mean(direct))


def test_coarsening_lower_bound_and_conservation():
    rng = np.random.default_rng(414)
    p, y = rng.dirichlet(np.ones(7), size=(2, 22))
    scores = composition(p, y)
    assert 0 < scores["total_floor"] <= scores["original_tv"] <= 1
    assert 0 <= scores["rescaled_tv"] <= 1
    assert composition(y, y)["rescaled_tv"] == pytest.approx(0)
