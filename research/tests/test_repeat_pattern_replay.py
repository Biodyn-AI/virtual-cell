"""Replay synthetic outcome streams and make sure corrupted reports are rejected."""
import json

import numpy as np
import pytest

from scripts import repeat_pattern_replay as audit
from scripts.repeat_pattern_score import measure


NAMES = ['recombined', 'factorized', 'independent', 'duplicate', 'nominee']


@pytest.fixture(scope='module')
def study():
    rng = np.random.default_rng(42)
    samples = []
    for i in range(4):
        codes = rng.integers(64, size=768, dtype=np.uint8)
        p = rng.random((len(NAMES), 768, 64), dtype=np.float32)
        p /= p.sum(-1, keepdims=True)
        p[i % 2, np.arange(768), codes] += .15
        p[i % 2] /= p[i % 2].sum(-1, keepdims=True)
        p[3] = p[0]
        samples.append((p, codes))
    args = (NAMES, list('abcd'), list('xxxy'), samples)
    return args, measure(*args, draws=128)


def test_replay_duplicate_forecasts_and_all_diagnostics(study):
    args, saved = study
    checked = audit.replay(*args, saved, draws=128)
    assert max(checked['max_absolute_deltas'].values()) < 2e-11
    assert checked['primary']['competitors'] == 22
    assert checked['batch']['sizes'] == [3, 1]
    assert not checked['replication_eligible'] and not checked['serial_passes']
    for label in ('primary', 'single', 'unweighted', 'batch', 'log_singles',
                  'factorized', 'independent', 'recombined', 'assignment'):
        assert checked[label]['winner'] == saved[label]['winner']
        for key in ('interval95', 'interval97_5', 'interval99_375'):
            np.testing.assert_allclose(checked[label][key], saved[label][key], atol=1e-12)
    assert checked['assignment']['permutation_p'] == saved['assignment']['permutation_p']
    json.dumps(checked, allow_nan=False)


def test_large_field_pair_indices_and_six_bit_scores():
    rng = np.random.default_rng(42)
    codes = rng.integers(64, size=768)
    prob = rng.random((151, 768, 64), dtype=np.float32)
    prob /= prob.sum(-1, keepdims=True)
    scores, log, shuffled = audit.donor(prob, codes, rng)
    pairs = 150*149//2
    assert scores.shape == (151 + 3*pairs,)
    assert log.shape == (151,) and shuffled.shape == (1000,)
    target = np.eye(64)[codes]
    for j, weight in enumerate((.5, .25, .75)):
        for offset, a, b in [(0, 0, 1), (149, 1, 2), (pairs-1, 148, 149)]:
            mixture = weight * prob[a].astype(float) + (1-weight) * prob[b].astype(float)
            direct = np.square(mixture - target).sum(1).mean()
            assert scores[150 + j*pairs + offset] == pytest.approx(direct, abs=1e-12)


@pytest.mark.parametrize('key', ['scores', 'log_scores', 'shuffle_scores'])
def test_reject_modified_participant_losses(study, key):
    args, saved = study
    array = np.array(saved[key])
    array[-1, -2] += .001
    with pytest.raises(ValueError, match=key):
        audit.replay(*args, {**saved, key: array.tolist()}, draws=128)


def test_reject_wrong_roster_group_or_partial_packets(study):
    (names, donors, batches, samples), saved = study
    for args in [(names[::-1], donors, batches, samples), (names, donors[::-1], batches, samples),
                 (names, donors, batches[::-1], samples), (names, donors, batches, samples[:-1]),
                 (names, donors, batches, samples + samples[:1])]:
        with pytest.raises(ValueError):
            audit.replay(*args, saved, draws=128)


def test_reject_changed_fixed_and_diagnostic_intervals_or_decision(study):
    args, saved = study
    for section, key in [('primary', 'interval99_375'), ('recombined', 'interval95'),
                         ('assignment', 'interval97_5'), ('batch', 'interval95')]:
        edited = json.loads(json.dumps(saved))
        target = edited[section]
        if section == 'primary':
            target = target['every_fixed_rival']['75:factorized+independent']
        target[key][1] += .01
        with pytest.raises(AssertionError):
            audit.replay(*args, edited, draws=128)
    for label in ('serial_passes', 'replication_eligible'):
        with pytest.raises(ValueError, match='decision'):
            audit.replay(*args, {**saved, label: not saved[label]}, draws=128)


def test_positive_assignment_and_tie_probability():
    donors, groups = [str(i) for i in range(15)], ['A']*6 + ['B']*9
    codes = np.arange(768) % 64
    prob = np.full((len(NAMES), 768, 64), 1/64)
    prob[-1] = np.eye(64)[codes]
    args = (NAMES, donors, groups, [(prob, codes)]*15)
    saved = measure(*args, draws=32)
    checked = audit.replay(*args, saved, draws=32)
    assert checked['serial_passes'] and checked['replication_eligible']
    assert checked['assignment']['permutation_p'] == 1/1001
    prob[:] = np.eye(64)[0]
    codes[:] = 0
    tied = measure(*args, draws=32)
    checked = audit.replay(*args, tied, draws=32)
    assert checked['primary']['percent'] is None
    assert checked['assignment']['permutation_p'] == 1
    # Sub-tolerance edits to losses must not change the tie decision.
    for row in tied['shuffle_scores']:
        row[0] += 1.5e-12
    tied['assignment']['permutation_p'] = 1000/1001
    with pytest.raises(ValueError, match='assignment probability'):
        audit.replay(*args, tied, draws=32)
