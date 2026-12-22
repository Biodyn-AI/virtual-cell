import numpy as np
import pytest

from scripts.repeat_percentile_decile import compare, membership, tail


def brute(scores):
    ordered = np.sort(scores)[::-1]
    threshold = ordered[int(len(scores)/10)]
    above = scores > threshold
    tied = scores == threshold
    return above + tied*((len(scores)/10-above.sum())/tied.sum())


def test_fractional_memberships_match_sorting():
    rng = np.random.default_rng(42)
    for n in (2, 9, 10, 11, 768):
        x = rng.integers(10, size=(20, n))
        np.testing.assert_allclose(membership(x), np.stack([brute(row) for row in x]))
        np.testing.assert_allclose(membership(x*0), .1)


def test_tail_probabilities_obey_predicted_mass_and_ties():
    rng = np.random.default_rng(42)
    p = rng.dirichlet(np.ones(65), size=(31, 6))
    result = tail(p.cumsum(2)[:, :, :-1])
    for j in range(6):
        remaining = .1
        score = np.zeros(len(p))
        for column in p[:, j].T[::-1]:
            fraction = min(remaining/column.mean(), 1.)
            score += column*fraction
            remaining = max(0., remaining-fraction*column.mean())
        np.testing.assert_allclose(result[:, j], score, atol=1e-12)
    np.testing.assert_allclose(result.mean(0), .1)
    np.testing.assert_allclose(tail(np.zeros((12, 6, 64))), .1)
    np.testing.assert_allclose(tail(np.ones((12, 6, 64))), .1)


def test_discrete_tail_equals_fractional_allocation_of_known_counts():
    rng = np.random.default_rng(37)
    y = rng.integers(65, size=(27, 6))
    p = tail((y[..., None] <= np.arange(64)).astype(float))
    np.testing.assert_allclose(p, membership(y.T).T, atol=1e-12)


def test_all_pair_scores_match_direct_sorting():
    rng = np.random.default_rng(902)
    y = rng.integers(20, size=(83, 6))
    bank = {str(i):rng.integers(8, size=y.shape)/7 for i in range(4)}
    bank['constant'] = np.full(y.shape, .5)
    names, loss, selected, target = compare(bank, y)
    assert len(names) == 23 and names[-1] == 'constant'
    np.testing.assert_allclose(loss[:, -1], .9)
    np.testing.assert_allclose(selected, .1)
    for j,name in enumerate(names):
        weight = .25 if name.startswith('25:') else .75 if name.startswith('75:') else .5
        a, b = name.split(':')[-1].split('+') if '+' in name else (name, name)
        score = bank[a] if a == b else weight*bank[a] + (1-weight)*bank[b]
        truth = 1-np.array([brute(v) @ brute(u) for v,u in zip(score.T,y.T)])/(len(y)/10)
        np.testing.assert_allclose(loss[:, j], truth, atol=1.e-12)
    np.testing.assert_allclose(target, membership(y.T).T)


def test_invalid_probabilities():
    with pytest.raises(ValueError):
        tail(np.linspace(1., 0., 64)[None, None, :].repeat(6, axis=1).repeat(100, axis=0))
