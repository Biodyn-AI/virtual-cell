"""Synthetic, independently enumerated cell-line controls for the eight-well task."""
import json
from itertools import permutations

import numpy as np
import pandas as pd
import pytest

from scripts.repeat_nci_surface_assignment import assignment


def _roster():
    return pd.DataFrame([
        ("A", "B", "P", "A/B"), ("B", "A", "Q", "A/B"),
        ("C", "D", "P", "C/D"), ("D", "C", "R", "C/D"), ("C", "D", "S", "C/D"),
        ("B", "A", "P", "A/B"), ("A", "B", "P", "A/B"), ("A", "C", "T", "A/C")
    ], columns=["first", "second", "line", "pair"], index=[9, 4, 3, 5, 1, 1, 6, 8])


def _physical_grids(values):
    # Three P records at A/B, with coordinate median equal to the first.
    other = np.arange(9).reshape(3, 3) * (-1.)**np.arange(9).reshape(3, 3)
    grids = [*values, values[0] + other, values[0] - 100*other, other + 1000]
    return np.array([np.delete(grid.T if i in (1, 3, 5) else grid, 4)
                     for i, grid in enumerate(grids)])


def test_assignment_matches_all_possible_permutations_and_random_whole_grids():
    rng = np.random.default_rng(763)
    observed = rng.integers(-20, 100, size=(5, 3, 3))
    predicted = observed + rng.integers(-15, 20, size=observed.shape)
    rows = _roster()
    y, pred = _physical_grids(observed), _physical_grids(predicted)
    actual = assignment(rows, y, pred, draws=131, permutations=179)
    assert (actual["pairs"], actual["lines"], actual["cells_and_pairs"]) == (2, 4, 5)
    assert (actual["permutations"], actual["draws"]) == (179, 131)
    json.dumps(actual, allow_nan=False)

    def errors(group, order):
        diff = observed[list(group)] - predicted[list(order)]
        return np.delete(abs(diff).reshape(len(group), 9), 4, axis=1).mean(1)

    rng = np.random.default_rng(20261216234)
    correct, expected, shuffled = [], [], np.zeros(179)
    for group in ([0, 1], [2, 3, 4]):
        correct.append(errors(group, group))
        expected.append(np.mean([errors(group, order) for order in permutations(group)], axis=0))
        for i in range(len(shuffled)):
            shuffled[i] += errors(group, rng.permutation(group)).mean() / 2
    score = np.mean([e.mean() for e in correct])
    random_error = np.mean([e.mean() for e in expected])
    assert actual["correct"] == pytest.approx(score)
    assert actual["random_expected_error"] == pytest.approx(random_error)
    assert actual["gain"] == pytest.approx(random_error - score)
    assert actual["permutation_p"] == (1 + sum(shuffled <= score + 1e-12)) / 180

    # Each resampled record keeps its gain against the complete observed pool.
    gain = np.concatenate(expected) - np.concatenate(correct)
    rng = np.random.default_rng(20261207)
    samples = []
    for size in (40, 40, 40, 11):
        pairs = rng.multinomial(2, [.5]*2, size=size)
        lines = rng.multinomial(4, [.25]*4, size=size)
        for a, b in zip(pairs, lines):
            w = a[[0, 0, 1, 1, 1]] * b[[0, 1, 0, 2, 3]] / [2, 2, 3, 3, 3]
            if w.sum():
                samples.append(np.average(gain, weights=w))
    for field, tail in [("interval95", .025), ("interval97_5", .0125), ("interval99_375", .003125)]:
        np.testing.assert_allclose(actual[field], np.quantile(samples, [tail, 1-tail]), atol=1e-6)
    rev = slice(None, None, -1)
    assert assignment(rows.iloc[rev], y[rev], pred[rev], draws=131, permutations=179) == actual


def test_identical_forecasts_count_permutation_ties_against_assignment():
    rows = _roster()
    y = np.arange(len(rows)*8).reshape(-1, 8).astype(float)
    actual = assignment(rows, y, np.zeros_like(y), draws=40, permutations=32)
    assert actual["gain"] == 0
    assert actual["permutation_p"] == 1
    assert actual["interval97_5"] == [0, 0]


def test_reject_incomplete_or_ineligible_grids():
    rows = _roster()
    y = np.ones((len(rows), 8))
    for bad in [y[:-1], y[:, :-1], y * np.inf]:
        with pytest.raises(ValueError):
            assignment(rows, y, bad)
    for bad in [rows.assign(pair="A/B"), rows.assign(line=None), rows.assign(line="P")]:
        with pytest.raises(ValueError):
            assignment(bad, y, y)
