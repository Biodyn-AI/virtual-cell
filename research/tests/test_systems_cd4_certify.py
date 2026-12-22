"""Synthetic tests for the CD4 reliability limitation and its independent checker."""
import itertools

import numpy as np
import pytest

from scripts import systems_cd4_certify as c
from scripts import systems_cd4_certify_check as audit


def loss_table(errors):
    """Compute each mixture directly from individual residual vectors."""
    entries = [*errors.transpose(2, 0, 1)]
    for frac in (.5, .25, .75):
        for a, b in itertools.combinations(range(errors.shape[-1]), 2):
            entries.append(frac * errors[..., a] + (1-frac) * errors[..., b])
    return np.stack([(v**2).mean(1) for v in entries], axis=1)


def test_quadratic_recovery_and_corrupt_score():
    errors = np.random.default_rng(128).normal(size=(9, 15, 5))
    scores = loss_table(errors)
    gram = np.einsum('tni,tnj->tij', errors, errors) / 15
    np.testing.assert_allclose(c.recover(scores, 5), gram, atol=1e-14)
    np.testing.assert_allclose(audit.reconstruct(scores, 5), gram, atol=1e-14)
    scores[8, -1] += .0001
    for implementation in (c.recover, audit.reconstruct):
        with pytest.raises(ValueError):
            implementation(scores, 5)


def test_exact_order_statistic_threshold():
    for draws, k in [(16384, 69), (65536, 274), (241, 1)]:
        assert c.failures(draws) == k
        values = np.ones(draws)
        values[:k] = 0.
        assert np.quantile(values, .05/12) > 0.
        values[k] = 0.
        assert np.quantile(values, .05/12) == 0.


def test_inequality_all_failure_subsets():
    # Allow failures even where the tangent itself stayed negative.
    rng = np.random.default_rng(917)
    x = rng.normal(size=(6, 9, 4))
    gram = c.recover(loss_table(x), 4)
    freqs = rng.dirichlet(np.ones(6), 9)
    rivals = freqs @ loss_table(x)
    best = rivals.min(1)
    for _ in range(10):
        anchor, weights = rng.dirichlet(np.ones(4), 2)
        line = c.tangents(gram, freqs, best, anchor)
        actual = freqs @ ((gram @ weights) @ weights) - best
        assert np.all(line @ weights <= actual)
        inequality = c.trimmed(line, 2)
        for failures in range(3):
            for bad in itertools.combinations(range(len(line)), failures):
                keep = [i for i in range(len(line)) if i not in bad]
                assert inequality @ weights <= actual[keep].sum()/len(line)
    with pytest.raises(ValueError):
        c.trimmed(line, len(line))


def toy_pair(conflict):
    rng = np.random.default_rng(63)
    pair = []
    for sign in (-1, 1):
        # A target that is always at .37 admits an exact .37 mixture. When
        # the two sites have opposite optimal endpoints no strict lead is possible.
        y = (.5 + sign*.5) if conflict else .37
        errors = rng.uniform(.5, 1.5, (6, 10, 1)) * (np.arange(2)-y)
        table = loss_table(errors)
        freqs = rng.multinomial(6, np.full(6, 1/6), size=512) / 6
        pair.append((c.recover(table, 2), freqs, (freqs @ table).min(1)))
    return pair


@pytest.mark.parametrize('conflict', [False, True])
def test_passable_and_impossible_cases(conflict):
    pair = toy_pair(conflict)
    cert, orders = c.search(pair, rounds=4)
    assert cert['excluded'] == conflict
    proof = audit.validate(pair, cert, orders)
    assert proof['excluded'] == conflict
    cert['mass'][0] = -1.
    with pytest.raises(ValueError):
        audit.validate(pair, cert, orders)


def test_repeated_draw_and_false_margin_rejected():
    pair = toy_pair(True)
    cert, orders = c.search(pair)
    bad = orders.copy()
    bad[0, 0, 0] = bad[0, 0, 1]
    with pytest.raises(ValueError):
        audit.validate(pair, cert, bad)
    cert['slack'] += .001
    with pytest.raises(ValueError):
        audit.validate(pair, cert, orders)


def test_nonpositive_gram_rejected():
    with pytest.raises(ValueError):
        audit.check_psd(np.array([[[1., 2.], [2., 1.]]]))
