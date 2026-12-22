"""Use artificial counts and receipts only."""
import gzip
import json
from hashlib import sha256

import numpy as np
import pytest

from scripts import repeat_reference_components as rc
from scripts import repeat_short_packets
from scripts.repeat_panel_holdout import digest
from scripts.repeat_surface_score import loss_table
from test_repeat_short_packets import seal, study


def test_shared_denominator_and_paired_resampling():
    rng = np.random.default_rng(42)
    full, short = rng.random((2, 4, 3, 6))
    for arm in (full, short):
        arm[:, 0] = arm[:, 1] + arm[:, 2]
    weights = rng.multinomial(4, [.25] * 4, 128)
    rows = rc.summarize(full, short, weights)
    for j, marker in enumerate(('all', *rc.TARGETS)):
        base = full[:, 0].mean(1) if j == 0 else full[:, 0, j - 1]
        for i, label in enumerate(('total', 'shift', 'centered')):
            delta = (short - full)[:, i]
            diff = delta.mean(1) if j == 0 else delta[:, j - 1]
            expected = 100 * (weights @ diff) / (weights @ base)
            row = rows[marker][label]
            assert row['cost_percent'] == pytest.approx(100 * diff.sum() / base.sum())
            np.testing.assert_allclose(row['interval97_5'], np.quantile(expected, [.0125, .9875]))
        assert rows[marker]['total']['cost_percent'] == pytest.approx(
            rows[marker]['shift']['cost_percent'] + rows[marker]['centered']['cost_percent'])
    full[:, :, 0] = 0
    no_loss = rc.summarize(full, short, weights)[rc.TARGETS[0]]['shift']
    assert no_loss['cost_percent'] is no_loss['interval97_5'] is None


def test_reference_prefix_and_disjoint_queries(tmp_path):
    a, b = tmp_path / 'full.npz', tmp_path / 'short.npz'
    ids = np.array([str(i) for i in range(896)])
    ref = dict(x=np.ones((128, 7), 'i4'), y=np.zeros((128, 6), 'i4'), reference_ids=ids[:128])
    visible = dict(ids=ids[128:], query=np.ones((768, 7), 'i4'))
    np.savez(a, **ref, **visible)
    packet = {**{k: v[:16] for k, v in ref.items()}, **visible}
    np.savez(b, **packet)
    rc.check_pair(a, b)
    for key in packet:
        changed = packet[key][::-1] if key.endswith('ids') else packet[key] + 1
        np.savez(b, **{**packet, key: changed})
        with pytest.raises(ValueError):
            rc.check_pair(a, b)
    np.savez(b, **packet)
    ref['reference_ids'][-1] = ids[-1]
    np.savez(a, **ref, **visible)
    with pytest.raises(ValueError):
        rc.check_pair(a, b)


@pytest.mark.parametrize('protocol,nominee,n', [(213, 'sparse', 128), (214, 'pooled', 128),
                                                (215, 'reliability', 16), (218, 'adaptive16', 16)])
def test_packet_marker_and_overall_scores(tmp_path, protocol, nominee, n):
    for folder in ('calibration', 'final', 'outcomes'):
        (tmp_path / folder).mkdir()
    rng = np.random.default_rng(protocol)
    names = [*reversed(rc.SHARED), nominee]
    bank = dict(methods=names, nominee=nominee)
    path = tmp_path / 'calibration' / 'person.npz'
    ids = np.arange(768).astype(str)
    np.savez(path, ids=ids, x=np.ones((n, 7), 'i4'), y=np.ones((n, 6), 'i4'),
             query=np.ones((768, 7), 'i4'), reference_ids=np.arange(768, 768 + n).astype(str))
    truth = rng.integers(10, size=(768, 6), dtype=np.int32)
    cdf = np.sort(rng.random((len(names), 768, 6, 64), dtype=np.float32), axis=-1)
    np.savez(tmp_path / 'outcomes' / path.name, ids=ids, y=truth)
    np.savez(tmp_path / 'final' / path.name, source=digest(path), ids=ids, names=names, cdf=cdf)
    bank.update(cli={'person': sha256(cdf[-1]).hexdigest()}, entries={'person': sha256(cdf).hexdigest()})
    marker = np.stack([loss_table(cdf[:, :, j:j+1], truth[:, j:j+1])[:len(names)] for j in range(6)])
    row = dict(methods=names[::-1], donors=['person'], scores=[marker.mean(0)[::-1]],
               marker_scores=[marker[:, ::-1]])
    values, y = rc.measure(tmp_path, bank, row, 0, protocol)
    np.testing.assert_array_equal(y, truth)
    np.testing.assert_allclose(values[:, 0], marker.T[::-1])
    for key in ('scores', 'marker_scores'):
        row[key][0].flat[-1] += .2
        with pytest.raises(AssertionError):
            rc.measure(tmp_path, bank, row, 0, protocol)
        row[key][0].flat[-1] -= .2


def test_replay_and_bank_binding(tmp_path):
    sites = ['Stanford', 'Berlin']
    auth = dict(banks={})
    for site in sites:
        path = tmp_path / (site + '_bank.json')
        path.write_text(json.dumps(dict(methods=[*rc.SHARED, 'sparse'], nominee='sparse')))
        auth['banks'][site] = digest(path)
    (tmp_path / 'authorized.json').write_text(json.dumps(auth))
    scores = tmp_path / 'scores.json.gz'
    report = dict(protocol=213, nominee='sparse', markers=list(rc.TARGETS), grid=rc.GRID.tolist(),
                  authorization=auth, primary_sites=sites, sites={s: {} for s in sites})
    scores.write_bytes(gzip.compress(json.dumps(report).encode()))
    sha = digest(scores)
    replay = dict(protocol=213, nominee='sparse', score_sha256=sha,
                  sites={s: dict(score_sha256=sha, bank_sha256=h) for s, h in auth['banks'].items()})
    receipt = tmp_path / 'replay.json'
    receipt.write_text(json.dumps(replay))
    rc.load(tmp_path, scores)
    for path in (scores, tmp_path / 'Stanford_bank.json'):
        saved = path.read_bytes()
        path.write_bytes(saved + b' ')
        with pytest.raises(ValueError):
            rc.load(tmp_path, scores)
        path.write_bytes(saved)
    replay['sites']['Berlin']['bank_sha256'] = '0' * 64
    receipt.write_text(json.dumps(replay))
    with pytest.raises(ValueError):
        rc.load(tmp_path, scores)


def test_paired_release_checks_against_queries_and_shared_weights(study, monkeypatch):
    parent, root = study
    repeat_short_packets.extract(parent, root)
    for folder in study:
        (folder / 'weights').mkdir()
        names = ['weights/stable.pt', 'weights/spectrum.pt']
        for key in names:
            (folder / key).write_text(key)
        seal(folder, 'design', names)

    def load(folder, path):
        banks, sites = {}, {}
        for site in repeat_short_packets.SITES:
            donors = json.loads((folder / (site + '.json')).read_bytes())['donors']
            sites[site] = dict(donors=sorted(donors), pools=[donors[k]['pool'] for k in sorted(donors)])
            banks[site] = dict(entries=donors)
        header = (dict(protocol=213, nominee='sparse') if folder == parent else
                  dict(protocol=215, nominee='reliability', secondary_to=213, reference_cells=16))
        return dict(**header, primary_sites=list(sites), sites=sites), banks, '0' * 64

    def measure(folder, bank, row, index, protocol):
        value = np.ones((8, 3, 6))
        value[:, 0] = 2.
        return (value if protocol == 213 else 1.1 * value), outcomes[folder]

    outcomes = {p: np.zeros((768, 6), 'i4') for p in study}
    monkeypatch.setattr(rc, 'load', load)
    monkeypatch.setattr(rc, 'measure', measure)
    report = rc.evaluate(parent, root, None, None, draws=64)
    for site, methods in report['sites'].items():
        assert len(report['donors'][site]) == 15
        assert set(methods) == {'nominees', *rc.SHARED}
        assert methods['nominees']['all']['total']['cost_percent'] == pytest.approx(10.)
    outcomes[root][0, 0] += 1
    with pytest.raises(ValueError, match='query measurements'):
        rc.evaluate(parent, root, None, None, draws=64)
    (root / 'weights/stable.pt').write_text('different')
    with pytest.raises(ValueError, match='Changed signed file'):
        rc.evaluate(parent, root, None, None, draws=64)
