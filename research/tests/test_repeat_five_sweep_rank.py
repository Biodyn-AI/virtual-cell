"""Compare ordered crossing probabilities and rank allocations with known solutions."""
import numpy as np
import pytest
from scipy.optimize import isotonic_regression
from scripts.repeat_five_reconcile import reconcile
from scripts.repeat_five_sweep_rank import category_masses, ranks_from_levels


def test_ties_keep_multiplicities_and_projection_matches_independent_solver():
    p = np.random.default_rng(39).random((64, 7))
    cut = np.array([0, 0, 1, 5, 5, 5, 9])
    masses, error = category_masses(p, cut)
    averaged = np.stack([p[:, cut == v].mean(1) for v in np.unique(cut)], 1)
    fit = [isotonic_regression(row, weights=[2, 1, 3, 1], increasing=False).x
           for row in averaged]
    assert masses.shape == (64, 5)
    assert masses.min() >= 0 and error < 1e-12
    np.testing.assert_allclose(masses.sum(1), 1)
    np.testing.assert_allclose(1 - masses.cumsum(1)[:, :-1], fit, atol=1e-14)


def test_all_equal_cuts_recover_one_cut_even_for_deterministic_probabilities():
    rng = np.random.default_rng(3)
    prob = rng.dirichlet(np.ones(16), size=(30, 6))
    p = rng.random((30, 6, 7))
    p[:, 0], p[:, 1] = 0., 1.
    initial, _ = reconcile(prob, p.mean(2))
    actual, simple, info = ranks_from_levels(prob, p, np.ones((6, 7)))
    np.testing.assert_allclose(actual, initial, atol=1e-11)
    assert np.max(abs(simple.mean(0) - .5)) < 1e-12
    assert info['mass'] < 1e-11


def test_uniform_density_gives_expected_category_midranks():
    # Four distinct categories have widths 1/5, 2/5, 0 and 2/5.
    levels = (np.array([0, 1, 1, 3, 3])[:, None] > np.arange(3)).astype(float)
    p = np.repeat(levels[:, None], 6, axis=1)
    actual, simple, _ = ranks_from_levels(np.ones((5, 6, 16))/16, p,
                                          np.tile([0, 2, 4], (6, 1)))
    np.testing.assert_allclose(simple[:, 3], [.1, .4, .4, .8, .8])
    np.testing.assert_allclose(actual, simple, atol=1e-12)


def test_cell_and_marker_order_do_not_affect_ranks():
    rng = np.random.default_rng(11)
    prob = rng.dirichlet(np.ones(16), size=(24, 6))
    p = rng.random((24, 6, 7))
    cuts = np.sort(rng.integers(0, 4, (6, 7)), axis=1)
    ranks, simple, _ = ranks_from_levels(prob, p, cuts)
    changed = ranks_from_levels(prob[::-1, ::-1], p[::-1, ::-1], cuts[::-1])
    for old, new in zip((ranks, simple), changed[:2]):
        np.testing.assert_allclose(old, new[::-1, ::-1], atol=2e-11)


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        category_masses(np.full((4, 2), .5), np.array([1, 0]))
    with pytest.raises(ValueError):
        category_masses(np.array([[np.nan]]), np.array([1]))
    with pytest.raises(ValueError):
        ranks_from_levels(np.ones((4, 6, 16)), np.ones((4, 6, 7)), np.zeros((6, 7)))
