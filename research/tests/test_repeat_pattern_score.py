"""Synthetic multiclass scores, withheld nominee and within-donor randomization."""
import json
from itertools import combinations

import numpy as np
import pytest

from scripts import repeat_pattern_score as score
from scripts.repeat_surface_confirmation import order


NAMES = ['independent', 'factorized', 'recombined', 'nominee']


def example(seed):
    rng = np.random.default_rng(seed)
    forecast = rng.random((len(NAMES), 768, 64), dtype=np.float32)
    forecast /= forecast.sum(-1, keepdims=True)
    return forecast, rng.integers(64, size=768, dtype=np.uint8)


def brier(prob, codes):
    return np.square(prob - np.eye(64)[codes]).sum(-1).mean()


def direct(forecast, codes):
    field = dict(zip(NAMES, forecast.astype(float)))
    scores = {k: brier(field[k], codes) for k in NAMES[:-1]}
    for tag, w in [('', .5), ('25:', .25), ('75:', .75)]:
        for left, right in combinations(NAMES[:-1], 2):
            scores[tag + left + '+' + right] = brier(w*field[left] + (1-w)*field[right], codes)
    scores[NAMES[-1]] = brier(field[NAMES[-1]], codes)
    return scores


def test_losses_match_explicit_mixtures_log_and_shuffled_codes():
    forecast, codes = example(9)
    forecast[-1, 0] = 0
    forecast[-1, 0, (int(codes[0])+1) % 64] = 1
    raw, log, perm = score.losses(forecast, codes, np.random.default_rng(42))
    expected = direct(forecast, codes)
    np.testing.assert_allclose(raw, [expected[k] for k in order(NAMES)], atol=1e-12, rtol=0.)
    smoothed = .999 * forecast.astype(float) + .001 / 64
    reference = -(np.eye(64)[codes] * np.log(smoothed)).sum(2).mean(1)
    np.testing.assert_allclose(log, reference, atol=1e-12, rtol=0.)
    assert perm.shape == (1000,)
    rng = np.random.default_rng(42)
    for actual in perm[:8]:
        assert actual == pytest.approx(brier(forecast[-1], rng.permutation(codes)), abs=1e-12)


def test_complete_field_single_and_grouped_diagnostics():
    inputs = [example(i) for i in range(4)]
    saved = score.measure(NAMES, list('abcd'), list('AABA'), iter(inputs), draws=16384)
    assert saved['batch']['sizes'] == [3, 1]
    assert saved['primary']['seed'] == 221 and saved['primary']['draws'] == 16384
    assert saved['primary']['serial_alpha'] == .05/(221*222)
    assert saved['primary']['competitors'] == 12 and saved['unweighted']['competitors'] == 6
    assert saved['single']['competitors'] == saved['log_singles']['competitors'] == 3
    assert set(saved['primary']['every_fixed_rival']) == set(saved['methods'][:-1])
    assert not saved['replication_eligible']
    rng = np.random.default_rng(20261215221)
    for i, (forecast, codes) in enumerate(inputs):
        explicit = direct(forecast, codes)
        assert list(explicit) == saved['methods']
        np.testing.assert_allclose(saved['scores'][i], list(explicit.values()), atol=1e-12, rtol=0.)
        _, log, perm = score.losses(forecast, codes, rng)
        np.testing.assert_array_equal(saved['log_scores'][i], log)
        np.testing.assert_array_equal(saved['shuffle_scores'][i], perm)
    scores = np.asarray(saved['scores'])
    groups = np.stack([scores[[0, 1, 3]].mean(0), scores[2]])
    assert saved['batch']['loss'] == pytest.approx(groups[:, -1].mean())
    counts = np.random.default_rng(221).multinomial(4, np.full(4, .25), size=16384)
    draws = counts @ scores / 4
    bounds = np.quantile(draws[:, :-1].min(1) - draws[:, -1], [.0125, .9875])
    np.testing.assert_allclose(saved['primary']['interval97_5'], bounds, atol=1e-12)
    for i, name in enumerate(NAMES[:-1]):
        assert saved[name]['winner'] == name
        assert saved[name]['gain'] == pytest.approx((scores[:, i] - scores[:, -1]).mean())
    json.dumps(saved, allow_nan=False)


def test_perfect_assignment_and_exact_ties():
    codes = np.arange(768) % 64
    forecast = np.full((4, 768, 64), 1/64)
    forecast[-1] = np.eye(64)[codes]
    donors, groups = [str(i) for i in range(15)], ['A'] * 7 + ['B'] * 8
    perfect = score.measure(NAMES, donors, groups, [(forecast, codes)]*15, draws=64)
    assert perfect['assignment']['permutation_p'] == 1/1001
    assert perfect['replication_eligible'] and perfect['serial_passes']
    forecast[:] = np.eye(64)[0]
    ties = score.measure(NAMES, donors, groups, [(forecast, codes * 0)]*15, draws=64)
    assert ties['assignment']['permutation_p'] == 1.
    assert ties['primary']['percent'] is None and not ties['replication_eligible']
    json.dumps(ties, allow_nan=False)


def test_reject_invalid_packets_or_misaligned_stream():
    forecast, codes = example(1)
    for probs, labels in [(forecast * .5, codes), (forecast, codes + 1),
                          (forecast, codes.astype(float)), (forecast[:, :2], codes[:2])]:
        with pytest.raises(ValueError):
            score.losses(probs, labels, np.random.default_rng(12))
    for names, donors, groups, count in [
            (NAMES, 'aa', 'AB', 2), (NAMES, 'ab', 'AA', 2), (NAMES, 'ab', 'AB', 1),
            (NAMES, 'ab', 'AB', 3), (NAMES[1:], 'ab', 'AB', 2),
            (NAMES + ['other'], 'ab', 'AB', 2)]:
        with pytest.raises(ValueError):
            score.measure(names, list(donors), list(groups), [(forecast, codes)] * count, draws=16)
