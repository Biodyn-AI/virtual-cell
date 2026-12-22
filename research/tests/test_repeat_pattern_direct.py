from itertools import combinations

import numpy as np
import pytest

from scripts import repeat_pattern_direct as direct


def test_additions_are_exact_and_use_no_nominee_mixtures():
    rng = np.random.default_rng(202)
    codes = rng.integers(64, size=47)
    probs = {k: rng.dirichlet(np.ones(64), len(codes)) for k in ('a', 'b', 'c', 'nominee')}
    extras = {k: rng.dirichlet(np.ones(64), len(codes)) for k in ('new1', 'new2')}
    truth = np.eye(64)[codes]
    def loss(p):
        return np.square(truth - p).sum(1).mean()
    names, added, own = direct.additional(list(probs), np.stack(list(probs.values())), extras, codes)
    expected = {name: loss(p) for name, p in extras.items()}
    individuals = dict(probs, **extras)
    for left, right in combinations([k for k in individuals if k != 'nominee'], 2):
        if right in extras:
            for tag, w in [('', .5), ('25:', .25), ('75:', .75)]:
                expected[tag+left+'+'+right] = loss(w*individuals[left]+(1-w)*individuals[right])
    assert len(names) == len(expected) == 23 and set(names) == set(expected)
    np.testing.assert_allclose(added, [expected[k] for k in names], atol=1e-14)
    assert {names[k] for k in own} == {'new1','new2','new1+new2','25:new1+new2','75:new1+new2'}


def test_complete_field_sizes_and_overlap_rejected():
    joint = np.full((151,2,64), 1/64)
    names = [str(i) for i in range(len(joint))]
    extras = {f'e{k}': joint[0] for k in range(8)}
    order, scores, own = direct.additional(names, joint, extras, np.zeros(2,dtype=int))
    assert len(order) == len(set(order)) == len(scores) == 3692 and len(own) == 92
    assert np.all(scores == 63/64)
    with pytest.raises(ValueError):
        direct.additional(names, joint, {'0':joint[0]}, np.zeros(2,dtype=int))


def test_smoothing_uses_only_ref_frequencies_and_respects_rare_classes():
    observed = np.tile([0,63], 64)
    predictions = {name: np.eye(64)[[63,0]] for name in direct.ENGINES}
    forecasts = direct.smooth(predictions, observed)
    assert len(forecasts) == 8
    for key in predictions:
        np.testing.assert_array_equal(forecasts[key], predictions[key])
        np.testing.assert_allclose(forecasts[key+'_smooth'], .9*predictions[key]+.1/64)
    predictions['joint_tabicl'] = np.eye(64)[[2,0]]
    with pytest.raises(ValueError):
        direct.smooth(predictions, observed)
