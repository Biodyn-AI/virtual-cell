import json
from hashlib import sha256

import numpy as np
import pytest

from scripts import repeat_adaptive_score as score
from scripts.repeat_sparse_replay import field


def test_full_roster_and_paired_reselection():
    names = [*score.CONVENTIONAL, 'sparse', *[f'model{i}' for i in range(30)], 'pooled']
    methods = field(names, protocol=214)[0]
    parent = np.full((4, 6, len(methods)), 4.)
    parent[:, :, -1] = 2.
    row = dict(methods=methods, donors=list('abcd'), pools=['B', 'A', 'A', 'A'],
               scores=parent.mean(1), marker_scores=parent)
    mixtures = np.array([[.2, 1.4], [1.4, .2], [1.4, .2], [1.4, .2]])
    new = np.tile([3., 1.5, 1., .4], (4, 6, 1))
    shuffles = np.ones((4, 1000))
    shuffles[:, 0] = .4 + 5.e-13
    result = score.summarize(row, mixtures, new, shuffles, draws=64, marker_draws=32)
    primary = result['primary']
    assert primary['competitors'] == len(primary['every_fixed_rival']) == 7321
    assert primary['winner'] == 'minimax'
    assert primary['seed'] == 217 and primary['serial_alpha'] == .05/(217*218)
    weights = np.random.default_rng(217).multinomial(4, [.25]*4, 64)/4
    gains = [min(w @ mixtures) - .4 for w in weights]
    np.testing.assert_allclose(primary['interval97_5'], np.quantile(gains, [.0125, .9875]))
    assert result['assignment']['permutation_p'] == 2/1001
    assert result['batch']['sizes'] == [3, 1]
    assert result['batch']['rival_loss'] == pytest.approx(.8)
    assert result['conventional']['competitors'] == 780
    assert set(result['direct']) == {'pooled', 'fixed', 'common', 'sparsity'}
    assert result['direct']['fixed']['gain'] == pytest.approx(2.6)
    assert result['direct']['pooled']['gain'] == pytest.approx(1.6)
    assert len(result['by_marker']) == 6
    for stats in result['by_marker'].values():
        assert stats['competitors'] == 7319 and stats['draws'] == 32
        assert stats['winner'] == 'sparsity'


def test_issued_forecasts_must_be_complete_early_and_unchanged(tmp_path):
    (tmp_path/'forecasts').mkdir()
    path = tmp_path/'forecasts/a.npz'
    path.write_bytes(b'example')
    manifest = tmp_path/'issued.sha256'
    manifest.write_text(f'{score.digest(path)}  forecasts/a.npz\n')
    utc = '2026-12-15T01:00:00Z'
    issued = dict(stage='issued', release=score.digest(manifest), verified_utc=utc)
    (tmp_path/'issued.json').write_text(json.dumps(issued))
    assert score.issuance(tmp_path, ['a'], utc) == issued
    with pytest.raises(ValueError):
        score.issuance(tmp_path, ['a', 'b'], utc)
    with pytest.raises(ValueError):
        score.issuance(tmp_path, ['a'], '2026-12-15T00:59:59Z')
    path.write_bytes(b'changed')
    with pytest.raises((AssertionError, ValueError)):
        score.issuance(tmp_path, ['a'], utc)


def test_mixture_order_and_parent_hash():
    spec = dict(names=['a', 'b'], deploy={'mean': [.5, .5], 'minimax': [.8, .2]})
    row = dict(scores=[[1., 4., 2.25, 2.]], methods=['a', 'b', 'a+b', 'pooled'])
    saved = [[2.25, 1.44]]
    np.testing.assert_allclose(score.mixtures(row, saved, spec), saved)
    with pytest.raises(ValueError):
        score.mixtures(row, [[1.44, 2.25]], spec)
    replay = dict(protocol=214, nominee='pooled', score_sha256='abc',
                  sites={s: {'score_sha256': 'abc'} for s in score.SITES})
    extra = dict(protocol=216, parent=214, parent_scores_sha256='abc', sites=dict.fromkeys(score.SITES))
    score.lineage(replay, extra, 'abc')
    for original, supplement, digest in [
        (replay, extra, 'other'), (replay, dict(extra, parent=213), 'abc'),
        (replay, dict(extra, parent_scores_sha256='other'), 'abc'),
        (dict(replay, protocol=215), extra, 'abc')
    ]:
        with pytest.raises(ValueError):
            score.lineage(original, supplement, digest)


def test_query_alignment_and_parent_loss(tmp_path):
    for directory in ('calibration', 'forecasts', 'standalone', 'outcomes'):
        (tmp_path/directory).mkdir()
    ids = np.array([f'cell{i}' for i in range(896)])
    filename = 'donor.npz'
    path = tmp_path/'calibration'/filename
    np.savez(path, ids=ids[128:], reference_ids=ids[:128], x=np.ones((128, 7), 'i4'),
             y=np.zeros((128, 6), 'i4'), query=np.ones((768, 7), 'i4'))
    source = score.digest(path)
    y = np.zeros((768, 6), 'i4')
    cdf = np.ones((4, 768, 6, 64), 'f4')
    cdf[0] = 0.
    np.savez(tmp_path/'forecasts'/filename, ids=ids[128:], source=source, names=score.NAMES, cdf=cdf)
    np.savez(tmp_path/'standalone'/filename, ids=ids[128:], source=source, cdf=cdf[1])
    sha = sha256(cdf[1]).hexdigest()

    def read():
        return score.person(tmp_path, tmp_path, 'donor', sha, np.zeros(6), np.random.default_rng(217))

    np.savez(tmp_path/'outcomes'/filename, ids=ids[128:], y=y)
    losses, shuffles = read()
    np.testing.assert_allclose(losses[:, 0], np.log1p(2048))
    assert not losses[:, 1:].any() and len(shuffles) == 1000
    np.savez(tmp_path/'outcomes'/filename, ids=ids[128:][::-1], y=y)
    with pytest.raises(ValueError):
        read()
    np.savez(tmp_path/'outcomes'/filename, ids=ids[128:], y=y+1)
    with pytest.raises(ValueError):
        read()


def test_perfect_rival_has_no_relative_gain():
    stats = score.compare(np.array([[0., 1.], [0., 1.]]), ['pooled', 'adaptive'], 32)
    assert stats['gain'] == -1 and stats['percent'] is stats['percent_uncertainty'] is None
