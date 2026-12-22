"""Test the high-error endpoint, input restrictions and assignment expectation."""
import numpy as np
import pytest

from scripts.repeat_nci_surface_reliability import design, events, line_assignment, models


def example():
    rng = np.random.default_rng(42)
    names = ['pooled','per_dose','neural_stack','tree_stack','minimum','nci']
    members = [str(i) for i in range(10)]
    bank = {k: rng.normal(size=(12, 8)) for k in names+members}
    return bank, members, np.arange(12)%3, np.arange(12)//3


def test_endpoint_is_absolute_mean_and_includes_exact_boundary():
    observed = np.zeros((3, 8))
    estimate = np.tile([10., -10.], (3, 4))
    estimate[1, 0] = 9.
    estimate[2] = 0.
    estimate[2, 0] = 80.
    np.testing.assert_array_equal(events(estimate, observed), [1, 0, 1])
    with pytest.raises(ValueError):
        events(estimate[:, :7], observed[:, :7])


def test_exclude_extraneous_bank_members_and_provide_matched_features():
    bank, members, lines, _ = example()
    peer = np.ones((12, 4))
    first = design(bank, members, lines, np.arange(3), peer)
    assert first.shape == (12, 71)
    second = design(dict(bank, outcome=np.full((12, 8), 500.)), members, lines, np.arange(3), peer*2.)
    np.testing.assert_array_equal(first[:, :-4], second[:, :-4])
    np.testing.assert_allclose(first[:, :8], .5*(bank['pooled']+bank['neural_stack']))


def test_assignment_matches_all_three_line_permutations_and_repeats():
    from itertools import permutations
    _, _, lines, pairs = example()
    p = np.array([.2, .5, .8])
    y = np.array([0., 0., 1.])
    expected = np.mean([np.square(np.array(v)-y).mean() for v in permutations(p)])
    idx = np.r_[0:12, 0:3]
    test = line_assignment(pairs[idx], lines[idx], p[lines[idx]], y[lines[idx]], draws=256, shuffles=80)
    assert test['random'] == pytest.approx(expected)
    assert test['correct'] == pytest.approx(np.square(p-y).mean())
    assert test['cells_and_pairs'] == 12


def test_model_bank_probabilities_and_weighted_prevalence():
    rng = np.random.default_rng(24)
    x = rng.normal(size=(200, 8))
    y = np.repeat([0, 1], [150, 50])
    p = models(x, y, x[:2], np.arange(200)%5, np.array([0, 6]), y, trees=3, iterations=2)
    assert len(p) == 16 and list(p)[-1] == 'full'
    assert all(v.shape == (2,) and np.min(v) > 0 and np.max(v) < 1 for v in p.values())
    np.testing.assert_allclose(p['constant'], .5)
    assert p['by_line'][1] == pytest.approx(.5)
