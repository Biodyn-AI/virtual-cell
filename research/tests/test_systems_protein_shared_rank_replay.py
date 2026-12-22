"""Small explicit query-pair comparisons for the independent 1037 reconstruction."""
import numpy as np
import pytest
from scipy.stats import rankdata

from scripts import systems_protein_shared_rank_replay as replay
from scripts.repeat_percentile_projection import project


def literal(x, y, query, draws, neighbor):
    combined = np.vstack([x, query])
    log = np.log1p(combined)
    norm = (log - log.mean(0)) / np.maximum(.3, log.std(0))
    ranks = (rankdata(combined, axis=0) - .5) / len(log)
    coords = np.c_[norm.clip(-3, 3), 3 * (ranks - .5)]
    delta = coords[len(x):, None] - coords[None, :len(x)]
    distances = (delta ** 2).sum(2)
    scale = np.maximum(.05, np.sort(distances)[:, neighbor - 1] / 3)
    weights = np.exp(-distances / scale[:, None]) * draws[:, None, :]
    weights /= weights.sum(2, keepdims=True)

    def ranks_for(w):
        result = []
        for column in y.T:
            # Score every query pair directly, allowing half credit for each tie.
            order = (1 + np.sign(column[:, None] - column[None, :])) / 2
            result.append((w @ order @ w.T).mean(1))
        return np.column_stack(result)
    return np.mean([ranks_for(w) for w in weights], axis=0), ranks_for(weights.mean(0))


def test_all_variants_match_explicit_query_comparisons():
    rng = np.random.default_rng(16)
    x = rng.poisson(.7, size=(128, 5))
    query = rng.poisson(.7, size=(11, 5))
    query[0] = 0
    x[:25] = 0
    y = rng.integers(0, 5, size=(128, 6))
    y[:, 1] = 3
    anchor = project(rng.normal(size=(11, 6)))
    draws = np.random.default_rng(1037).standard_exponential((64, 128))
    joint, independent = literal(x, y, query, draws, 12)
    correction = joint - independent
    assert np.abs(correction).max() > 1e-6
    expected = [project(anchor + correction), joint, independent,
                project(anchor + correction/2), project(anchor + 2*correction),
                project(anchor - correction), project(anchor + np.roll(correction, 1, 0))]
    for neighbor in (6, 24):
        j, i = literal(x, y, query, draws, neighbor)
        expected.append(project(anchor + (j-i)))
    expected.append(literal(x, y, query, np.ones((1, 128)), 12)[0])
    actual = replay.rebuild(x, y, query, anchor)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13)
    np.testing.assert_allclose(actual.mean(1), .5, rtol=0, atol=1e-13)
    np.testing.assert_allclose(actual[[1, 2, 9], :, 1], .5, atol=1e-13)


def test_equal_reference_profiles_make_all_queries_exchangeable():
    x = np.zeros((128, 5), int)
    y = np.arange(128 * 6).reshape(128, 6)
    query = np.array([[0] * 5, [1] * 5, [300] * 5])
    expected = np.full((3, 6), .5)
    np.testing.assert_allclose(replay.rebuild(x, y, query, expected), .5, atol=1e-13)


def test_identity_and_calibration_disjointness():
    query = np.arange(30)
    reference = np.arange(30, 158)
    replay.check_ids(query, reference, query, query)
    for refs, earlier, current in [(reference - 1, query, query),
                                    (np.zeros(128), query, query),
                                    (reference, query[::-1], query),
                                    (reference, query, np.roll(query, 1))]:
        with pytest.raises(ValueError):
            replay.check_ids(query, refs, earlier, current)


def test_forecast_drift_in_control_rejected_even_with_unchanged_mean():
    raw = np.full((10, 4, 6), .5)
    assert np.max(replay.errors(raw, raw)) == 0
    changed = raw.copy()
    changed[-1, :2, 2] += [1e-5, -1e-5]
    with pytest.raises(ValueError):
        replay.errors(raw, changed)


@pytest.mark.parametrize('key', ['anchor', 'prior', 'lock'])
def test_wrong_origin_rejected_before_loading_cells(monkeypatch, key):
    note = dict(study=1037, names=replay.NAMES, plan=replay.PLAN, anchor=replay.CENTER,
                prior=replay.prior.MANIFEST,
                lock='2085e699821da192009b79b6e0532a7f612928c448606ace60e91799a3ec7db9')
    note[key] = '0' * 64
    monkeypatch.setattr(replay, 'read', lambda _: note)
    monkeypatch.setattr(replay, 'checked', lambda path, pin: path)
    with pytest.raises(ValueError, match='Origin'):
        replay.review(replay.Path('absent'), 'fake')
