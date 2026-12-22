import numpy as np
import pytest

from scripts import repeat_external_ties as ties


def test_separate_numerical_and_exact_ties_without_changing_ranks():
    names = ['runner', 'one', 'copy', 'rounding', 'nominee']
    losses = np.array([[3., 1., 1., 1.+1e-12, 3.], [1., 3., 3., 3.+1e-12, 1.]])
    stats = dict(winner='runner', rank=1, competitors=4, rival_loss=2., loss=2.)
    summary = ties.audit(losses, names, stats)
    assert summary['rivals_at_minimum'] == ['runner', 'one', 'copy']
    assert summary['rivals_equal_to_nominee'] == ['runner', 'one', 'copy']
    assert summary['near_minimum_only'] == ['rounding']
    assert summary['near_nominee_only'] == ['rounding']
    with pytest.raises(ValueError):
        ties.audit(losses, names, dict(stats, winner='rounding'))
    with pytest.raises(ValueError):
        ties.audit(losses, names, dict(stats, rank=2))


def test_unique_strict_rival_and_separate_nominee_ties():
    losses = np.tile([2., 1., 2., 2.+1e-12, 2.], (4, 1))
    row = ties.audit(losses, ['a', 'b', 'c', 'd', 'nominee'],
                     dict(winner='b', rank=2, competitors=4, rival_loss=1., loss=2.))
    assert row['rivals_at_minimum'] == ['b']
    assert row['rivals_equal_to_nominee'] == ['a', 'c']
    assert row['near_minimum_only'] == [] and row['near_nominee_only'] == ['d']


def test_reported_mean_order_and_paired_losses_must_agree():
    scores = np.ones((3, 3))
    table = {'first': {'loss': 1. + 2e-16}, 'second': {'loss': 1.}}
    stats = dict(winner='second', rank=1, competitors=2, rival_loss=1., loss=1., every_fixed_rival=table)
    names = ['first', 'second', 'nominee']
    assert ties.audit(scores, names, stats)['near_minimum_only'] == ['first']
    scores[2, 0] = 3.
    with pytest.raises(ValueError):
        ties.audit(scores, names, stats)
