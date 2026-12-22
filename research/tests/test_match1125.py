from itertools import permutations

import numpy as np
import pytest

from scripts.match1125 import banks, assignment, similarity, grade, summarize


def test_independent_banks_match_without_using_position():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(12, 9))
    left, right, key = banks(x, x, rng)
    np.testing.assert_equal(left, right[key])
    assert (key != np.arange(12)).any()
    assert grade(similarity(left, right, True), key) == (1., 1.)
    with pytest.raises(ValueError):
        banks(x, x[:-1], rng)


def test_assignment_matches_exhaustive_search_and_avoids_greedy_collision():
    score = np.array([[6., 5., 0.], [5., 1., 1.], [0., 0., 4.]])
    expected = max(permutations(range(3)), key=lambda p: sum(score[i, j] for i, j in enumerate(p)))
    assert tuple(assignment(score)) == expected
    assert grade(score, np.array(expected)) == (1., 2/3)
    assert grade(np.ones((4, 4)), np.arange(4))[1] == .25


def test_unequal_strata_and_full_mixture_search():
    score = np.eye(4)
    examples = {}
    for program, name, key in [('a', 'one', [0, 1, 2, 3]), ('a', 'two', [1, 2, 3, 0]),
                               ('b', 'three', [1, 2, 3, 0])]:
        examples[name] = (program, np.array(key), {'expanded_raw': score, 'other': -score, 'bidirectional': score})
    summary = summarize(examples)
    assert summary['pooled']['assigned'] == .25
    assert summary['pooled']['controls'] == 11
    assert not summary['passed']
