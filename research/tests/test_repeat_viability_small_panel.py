"""Check panel selection, confidence limits, ties and removal of shared drugs."""
import hashlib

import numpy as np
import pytest

from scripts.repeat_viability_small_panel import choose, summarize


def test_selection_is_immutable_under_repetitions():
    labels = [str(i)+'/a' for i in range(24)]
    expected = sorted(labels, key=lambda x: hashlib.sha256(('314/'+x).encode()).hexdigest())[:18]
    assert choose(labels[::-1]+labels) == expected
    with pytest.raises(ValueError):
        choose(labels[:10])


def test_simultaneous_omission_and_draws():
    pairs = ['a/b', 'a/c', 'c/d', 'd/e']
    loss = np.array([[.4, .9, .8], [.1, 1., .7], [.8, .2, .5], [1., .2, .4]])
    weights = np.array([[1, 1, 1, 1], [3, 0, 0, 1], [0, 2, 1, 1], [0, 0, 0, 4]])/4.
    stats, omissions = summarize(pairs, ['first', 'second', 'model'], loss, [0, 1], weights)
    assert stats['winner'] == 'first'
    assert omissions['drug']['a']['winner'] == 'second'
    assert omissions['drug']['a']['pairs'] == 2
    assert omissions['pair']['a/b']['pairs'] == 3
    draws = weights @ loss
    rival = draws[:, :2].min(1)
    pct = 100.*(1.-draws[:, 2]/rival)
    np.testing.assert_allclose([stats['lower_pct_97_5'], stats['upper_pct_97_5']], np.percentile(pct, [1.25, 98.75]))
    new = 100.*(1.-draws[:, 2]*(1.-stats['cut_pct']/100.)/rival)
    assert abs(np.percentile(new, 1.25)) < 1.e-10


def test_exact_tie_is_not_better():
    loss = np.ones((3, 3))
    record, _ = summarize(['a/b', 'b/c', 'c/a'], ['alpha', 'beta', 'model'], loss,
                          [0, 1], np.eye(3))
    assert record['rank'] == 1 and record['ties'] == 2
    assert record['cut_pct'] == 0. and record['lower_pct_97_5'] == 0.
    with pytest.raises(ValueError):
        summarize(['a/b', 'b/c', 'c/a'], ['alpha', 'beta', 'model'], loss, [2], np.eye(3))
