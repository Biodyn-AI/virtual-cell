from itertools import combinations
import numpy as np
import pytest

from scripts.repeat_protein_subsets import envelopes, worst_relative


def literal(own, rivals, k):
    gaps, ratios = [], []
    for ids in combinations(range(len(own)), k):
        a, b = own[list(ids)].mean(), rivals[list(ids)].mean(0)
        gaps.append((b-a).min())
        ratios.append((100*(1-a/b)).min())
    return min(gaps), min(ratios)


def test_all_sizes_against_enumeration():
    rng = np.random.default_rng(525)
    own = rng.uniform(.03, 1, 9)
    rivals = rng.uniform(.02, 1, (9, 120))
    gaps, indices = envelopes(own, rivals)
    for k in range(1, len(own)+1):
        gap, pct = literal(own, rivals, k)
        assert abs(gap-gaps[k-1]) < 1e-14
        selected = np.sort(rivals[:, indices[k-1]] - own)[:k].mean()
        assert abs(selected - gap) < 1e-14
        estimate, _, ids, certificate = worst_relative(own, rivals, k)
        assert len(set(ids)) == k and certificate < 1e-12
        assert abs(estimate - pct) < 1e-10
    assert np.all(np.diff(gaps) >= -1e-14)


def test_absolute_and_relative_can_have_different_witnesses():
    own = np.array([4., .1, 2.])
    rivals = np.array([[3., 6.], [.3, .01], [3., 4.]])
    assert envelopes(own,rivals)[1][0] == 0
    pct, method, ids, gap = worst_relative(own,rivals,1)
    assert method == 1 and list(ids) == [1] and abs(pct+900.) < 1e-10 and gap < 1e-12


def test_ties_and_row_permutation():
    own = np.arange(1., 7.)
    rivals = np.column_stack([own*1.1, own, own])
    assert np.all(envelopes(own, rivals)[0] == 0.)
    assert worst_relative(own, rivals, 4)[0] == 0.
    scaled = rivals * np.arange(1,7)[:,None]
    direct = worst_relative(own,scaled,3)[0]
    assert abs(worst_relative(own[::-1],scaled[::-1],3)[0]-direct) < 1e-12


def test_invalid_inputs():
    y = np.ones(6)
    for bad in (y*0, y*-1, y*np.nan, y[:-1]):
        with pytest.raises(ValueError):
            envelopes(bad,y[:,None])
    for k in (0,7):
        with pytest.raises(ValueError):
            worst_relative(y,y[:,None],k)
