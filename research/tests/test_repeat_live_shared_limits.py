"""Direct checks of integer ceilings, inactive support, ties and zero-error comparators."""
from fractions import Fraction
from itertools import product

import numpy as np
from scripts.repeat_live_shared_limits import (
    M, U, SCALE, bracket, bounds, upper_losses, ceilings, weights_by_draw)


def exact(scores, y, rec, mass, block):
    """Enumerate all contiguous partitions of the distinct scores in a block."""
    sizes = np.bincount(rec)
    total = Fraction()
    for key in np.unique(block):
        ids = np.where((block == key) & (mass[rec] > 0))[0]
        if len(ids) == 0:
            continue
        _, g = np.unique(scores[ids], return_inverse=True)
        weights = [Fraction(int(mass[j]), int(sizes[j])) for j in rec[ids]]
        best = sum(weights)
        for bits in product([0, 1], repeat=g.max()):
            part = np.cumsum([0, *bits])[g]
            means = []
            for j in np.unique(part):
                here = np.flatnonzero(part == j)
                event = sum(weights[i] * int(y[ids[i]]) for i in here)
                means.append(event / sum(weights[i] for i in here))
            if means == sorted(means):
                loss = sum(w * (int(y[i]) - means[k])**2 for i, w, k in zip(ids, weights, part))
                best = min(best, loss)
        total += best
    return total / int(sum(mass))


def panel():
    s = np.array([.13, .13, .4, .45, .2, .5, .99, .32])
    y = np.array([1, 0, 0, 1, 0, 0, 1, 0], bool)
    f = np.array([0, 0, 0, 1, 1, 2, 2, 2])
    t = np.array([36, 36, 38, 36, 38, 38, 38, 40])
    draws = np.array([[1, 1, 1], [1, 0, 1], [0, 2, 1], [0, 3, 0], [1, 1, 0]])
    return s, y, f, t, draws


def test_brackets_against_exact_solutions():
    s, y, f, t, draws = panel()
    for label, blocks in [('global', 0*f), ('recording', f), ('clock', t), ('image', f*100+t)]:
        lo, hi = bounds(s, y, f, t, draws, label).T
        for row, left, right in zip(draws, lo, hi):
            truth = exact(s, y, f, row, blocks)
            den = int(row.sum()) * SCALE
            assert Fraction(int(left), den) <= truth <= Fraction(int(right), den)
            assert (right-left) / den < 1.e-5


def test_loose_witness_cannot_refute_feasibility():
    w, e = np.array([[1, 3, 4]]), np.array([[1, 0, 3]])
    for q in [[0, 0, 0], [0, U, U], [0, 0, U], [U, U, U]]:
        low, high = bracket(w, e, np.array([q]))[0]
        # Optimal means are 1/4 and 3/4, unnormalized error is 3/2.
        assert low <= 3*U//2 <= high
    with np.testing.assert_raises(ValueError):
        bracket(w, e, np.array([[U, 0, 0]]))


def test_dropped_positive_mass_and_empty_clocks():
    s, y, f, t, draws = panel()
    y[f == 1] = False
    for label in ('global', 'recording', 'clock', 'image'):
        limits = bounds(s, y, f, t, draws, label)
        np.testing.assert_array_equal(limits[3], 0)
        np.testing.assert_array_equal(bounds(s, y*False, f, t, draws, label), 0)
    # Omitted clocks have no weight rather than a fictitious negative.
    counts = weights_by_draw(y, f, t, draws)
    assert counts['empty'][3] == 4 and counts['negative'][3] == 2
    assert counts['empty'][0] == 3 and counts['negative'][0] == 1


def test_all_positive_and_identical_scores():
    s, y, f, t, draws = panel()
    same = bounds(s*0., y, f, t, draws, 'global')
    perfect = bounds(y.astype(float), y, f, t, draws, 'global')
    assert np.all(same[:, 0] > perfect[:, 1])
    q = bounds(s, np.ones_like(y), f, t, draws, 'clock')
    assert not q[:, 0].any()


def test_pair_upward_rounding_including_exact_zeros():
    s, y, f, t, draws = panel()
    probs = np.column_stack([s, 1.-s, y])
    ranked = ['a', 'b', 'c', 'a+b', 'a+c']
    candidates = upper_losses(probs, ['a', 'b', 'c'], ranked, y, f)
    for k, key in enumerate(ranked):
        ids = [ord(v)-ord('a') for v in key.split('+')]
        for g in np.unique(f):
            v = np.flatnonzero(f == g)
            truth = sum((sum(Fraction(probs[i,j]) for j in ids)/len(ids)-int(y[i]))**2 for i in v)/len(v)
            guess = Fraction(int(candidates[g,k]), SCALE)
            assert truth <= guess <= truth + Fraction(1, 2**21)
    assert (candidates[:, 2] == 0).all()


def test_outward_ratios_and_zero_pair():
    loss = np.array([0, 9, 2**59+4, 2**59+8], dtype=np.int64)
    lower = np.array([0, 11, 2**59+5, 2**59-7], dtype=np.int64)
    draws = np.array([3, 3, 275, 275])
    abs_gain, percent = ceilings(loss, lower, draws)
    assert abs_gain[0] == 0 and np.isnan(percent[0])
    for k in range(1, len(loss)):
        delta = int(loss[k]-lower[k])
        assert Fraction(abs_gain[k]) >= Fraction(delta, int(draws[k])*SCALE)
        assert Fraction(percent[k]) >= Fraction(delta*100, int(loss[k]))
    assert SCALE == M*U


def test_bad_inputs_and_incomplete_recordings():
    s, y, f, t, mass = panel()
    for draws in (mass*0, -mass, mass*500, mass.astype(float)):
        with np.testing.assert_raises(ValueError):
            bounds(s, y, f, t, draws)
    with np.testing.assert_raises(ValueError):
        bounds(s, y, 2*f, t, mass)
    with np.testing.assert_raises(ValueError):
        bounds(s, y, f, t+10, mass)
